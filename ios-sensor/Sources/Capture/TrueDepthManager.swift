import ARKit
import AVFoundation
import Combine
import UIKit

struct SensorPreview {
    var mouth: UIImage?
    var lower: UIImage?
    var depth: UIImage?
    var tracked = false
    var detail = "请竖放手机，正对镜头"
    var meshCount = 0
    var fps = 0.0
    var depthFPS = 0.0
    var validDepth: Double?
    var skewMS: Double?
    var trackingLoss = 0
    var estimatedDrops = 0
}

@MainActor
final class TrueDepthManager: ObservableObject {
    @Published private(set) var running = false
    @Published private(set) var preview = SensorPreview()
    @Published private(set) var failure: String?
    private var session: ARSession?
    private var processor: FrameProcessor?
    var onPacket: ((Data) -> Void)?
    var onStop: (() -> Void)?

    func start() {
        guard !running else { return }
        failure = nil
        guard ARFaceTrackingConfiguration.isSupported,
              AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) != nil else {
            failure = "需要带 TrueDepth 前置相机的 iPhone 真机。"
            return
        }
        guard AVCaptureDevice.authorizationStatus(for: .video) != .denied,
              AVCaptureDevice.authorizationStatus(for: .video) != .restricted else {
            failure = "请在「设置」中允许 SilentSensor 使用相机。"
            return
        }
        let config = ARFaceTrackingConfiguration()
        config.isLightEstimationEnabled = false
        config.maximumNumberOfTrackedFaces = 1
        config.providesAudioData = false
        if let format = ARFaceTrackingConfiguration.supportedVideoFormats.first(where: { $0.framesPerSecond == 60 }) {
            config.videoFormat = format
        }
        let session = ARSession()
        let worker = FrameProcessor(targetFPS: config.videoFormat.framesPerSecond)
        worker.didProcess = { [weak self, weak worker] packet, preview in
            DispatchQueue.main.async {
                guard let self, let worker, self.processor === worker else { return }
                if let preview { self.preview = preview }
                self.onPacket?(packet)
            }
        }
        worker.didFail = { [weak self, weak worker] error in
            DispatchQueue.main.async {
                guard let self, let worker, self.processor === worker else { return }
                self.stop()
                self.failure = error
            }
        }
        processor = worker
        self.session = session
        session.delegateQueue = DispatchQueue(label: "org.silentinput.capture", qos: .userInitiated)
        session.delegate = worker
        running = true
        UIApplication.shared.isIdleTimerDisabled = true
        session.run(config)
    }

    func stop() {
        onStop?()
        session?.pause()
        session?.delegate = nil
        processor = nil
        session = nil
        running = false
        preview = SensorPreview()
        UIApplication.shared.isIdleTimerDisabled = false
    }
}

// One worker per AR session. ARFrames and pixel buffers never leave its serial queue.
private final class FrameProcessor: NSObject, ARSessionDelegate {
    var didProcess: ((Data, SensorPreview?) -> Void)?
    var didFail: ((String) -> Void)?
    private let targetFPS: Double
    private var topology: FaceTopology?
    private var eyeDistance: Float = 0
    private var seq: UInt32 = 0
    private var lastFrame: Double = 0
    private var lastDepth: Double = 0
    private var window: Double = 0
    private var frameCount = 0
    private var depthCount = 0
    private var lastPreview: Double = 0
    private var stats = SensorPreview()

    init(targetFPS: Int) { self.targetFPS = Double(targetFPS) }

    func session(_ session: ARSession, didFailWithError error: Error) {
        didFail?("相机停止。\(error.localizedDescription)")
    }

    func sessionWasInterrupted(_ session: ARSession) {
        didFail?("相机使用被打断，请重新启动预览。")
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let time = frame.timestamp
        guard time.isFinite, time > lastFrame else { return }
        seq &+= 1
        if lastFrame > 0 {
            stats.estimatedDrops += max(0, Int(((time - lastFrame) * targetFPS).rounded()) - 1)
        } else {
            window = time
        }
        frameCount += 1
        lastFrame = time
        let update = time - lastPreview >= 0.1
        if update { lastPreview = time }

        let face = frame.anchors.lazy.compactMap { $0 as? ARFaceAnchor }.first { $0.isTracked }
        let crops = face.flatMap { extract(frame, $0) }
        let depthTime = frame.capturedDepthDataTimestamp
        let depth = crops?.depth
        if let depth, depthTime > lastDepth {
            lastDepth = depthTime
            depthCount += 1
            stats.skewMS = abs(depthTime - time) * 1000
            if time - lastDepthPreview > 0.1 {
                lastDepthPreview = time
                displayDepth(depth)
            }
        }
        if face == nil { stats.trackingLoss += 1 }
        if time - window >= 1 {
            stats.fps = Double(frameCount) / (time - window)
            stats.depthFPS = Double(depthCount) / (time - window)
            window = time
            frameCount = 0
            depthCount = 0
        }
        if update {
            stats.tracked = face != nil
            stats.meshCount = crops?.ids.count ?? 0
            stats.mouth = crops?.mouth.flatMap { Self.image($0) }
            stats.lower = crops?.rgb.flatMap { Self.image($0, rgb: true) }
            if crops?.rgb == nil || time - lastDepthPreview > 0.5 {
                stats.validDepth = nil
                stats.depth = nil
                stats.skewMS = nil
            }
            if face == nil {
                stats.detail = "请正对前置镜头"
            } else if crops?.mouth == nil || crops?.rgb == nil {
                stats.detail = "请将面部居中，稍微后退"
            } else if stats.depth == nil {
                stats.detail = "面部已定位，等待深度帧"
            } else {
                stats.detail = "请检查口型居中、深度对齐"
            }
        }
        let packet = SI02PacketEncoder.encode(
            seqID: seq, timestamp: time, depthTimestamp: depth == nil ? 0 : depthTime,
            tracked: face != nil, mouth: crops?.mouth, lowerRGB: crops?.rgb, depth: depth,
            meshIDs: crops?.ids ?? [], vertices: crops?.mesh ?? []
        )
        didProcess?(packet, update ? stats : nil)
    }

    private struct Crops {
        let ids: [UInt16]
        let mesh: [SIMD3<Float>]
        var mouth: Data?
        var rgb: Data?
        var depth: Data?
    }

    private func extract(_ frame: ARFrame, _ face: ARFaceAnchor) -> Crops? {
        let vertices = face.geometry.vertices
        if topology == nil {
            let lhs = face.leftEyeTransform.columns.3
            let rhs = face.rightEyeTransform.columns.3
            let eyes = (lhs + rhs) / 2
            let center = SIMD3<Float>(eyes.x, eyes.y, eyes.z)
            eyeDistance = min(0.08, max(0.05, simd_distance(lhs, rhs)))
            // Choose the same lower-face IDs across takes using the neutral mesh.
            let reference = ARFaceGeometry(blendShapes: [:]) ?? face.geometry
            topology = FaceTopology(vertices: reference.vertices,
                                    triangles: reference.triangleIndices, eyes: center)
        }
        guard let topology, let center = topology.mouthCenter(vertices) else { return nil }
        var result = Crops(ids: topology.ids, mesh: topology.ids.map { vertices[Int($0)] })
        let native = frame.camera.imageResolution
        let viewport = CGSize(width: native.height, height: native.width)
        let inv = frame.displayTransform(for: .portrait, viewportSize: viewport).inverted()
        // Project in one viewport, undo ARKit's display rotation/mirroring, and sample
        // top-left native sensor coordinates directly. Local +x is the subject's left.
        func sensorPoint(_ local: SIMD3<Float>) -> SIMD2<Float> {
            let world = face.transform * SIMD4<Float>(local, 1)
            let p = frame.camera.projectPoint(SIMD3(world.x, world.y, world.z),
                                              orientation: .portrait, viewportSize: viewport)
            let uv = CGPoint(x: p.x / viewport.width, y: p.y / viewport.height).applying(inv)
            return SIMD2(Float(uv.x), Float(uv.y))
        }
        func crop(_ origin: SIMD3<Float>, width: Float) -> SensorCrop? {
            SensorCrop(center: sensorPoint(origin),
                       right: sensorPoint(origin + SIMD3(width / 2, 0, 0)),
                       down: sensorPoint(origin - SIMD3(0, width / 2, 0)))
        }
        // At a 96px model input width this targets ~54px between eye centers.
        // Width is independent of how far the lips open or stretch.
        let mouth = crop(center, width: eyeDistance * (96 / 54))
        let lower = crop(center - SIMD3(0, 0.024, 0), width: eyeDistance * 2.55)
        let buffer = frame.capturedImage
        if CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
           CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess {
            defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
            let w = CVPixelBufferGetWidth(buffer)
            let h = CVPixelBufferGetHeight(buffer)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
            if let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)?.assumingMemoryBound(to: UInt8.self),
               let uv = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)?.assumingMemoryBound(to: UInt8.self) {
                result.mouth = mouth?.color(width: w, height: h, y: y, yStride: stride)
                result.rgb = lower?.color(width: w, height: h, y: y, yStride: stride,
                                         uv: uv, uvStride: CVPixelBufferGetBytesPerRowOfPlane(buffer, 1))
            }
        }
        // ARKit supplies depth less often than RGB. Never gate on even/odd RGB frames
        // or reuse the previous depth as a current frame.
        if let lower, let depth = frame.capturedDepthData,
           frame.capturedDepthDataTimestamp.isFinite, frame.capturedDepthDataTimestamp > 0 {
            let map = depth.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32).depthDataMap
            let w = CVPixelBufferGetWidth(map)
            let h = CVPixelBufferGetHeight(map)
            // AVDepthData is registered to its companion image. Don't silently
            // stretch a different aspect ratio into a plausible-looking crop.
            if abs(Double(w) / Double(h) - native.width / native.height) < 0.01,
               CVPixelBufferLockBaseAddress(map, .readOnly) == kCVReturnSuccess {
                defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
                if let ptr = CVPixelBufferGetBaseAddress(map)?.assumingMemoryBound(to: Float.self) {
                    result.depth = lower.depth(width: w, height: h, meters: ptr,
                                               stride: CVPixelBufferGetBytesPerRow(map) / MemoryLayout<Float>.stride)
                }
            }
        }
        return result
    }

    private var lastDepthPreview: Double = 0

    private func displayDepth(_ data: Data) {
        data.withUnsafeBytes { raw in
            let pixels = raw.bindMemory(to: Float16.self)
            let valid = pixels.filter { $0.isFinite }.map(Float.init)
            stats.validDepth = Double(valid.count) / Double(pixels.count)
            guard !valid.isEmpty else { stats.depth = nil; return }
            let center = valid[valid.count / 2]
            let luma = Data(pixels.map { z in
                z.isFinite ? UInt8(max(1, min(255, 128 + center - Float(z)))) : 0
            })
            stats.depth = Self.image(luma)
        }
    }

    private static func image(_ data: Data, rgb: Bool = false) -> UIImage? {
        let n = SensorCrop.side
        let bpp = rgb ? 3 : 1
        guard let provider = CGDataProvider(data: data as CFData),
              let cg = CGImage(width: n, height: n, bitsPerComponent: 8, bitsPerPixel: bpp * 8,
                               bytesPerRow: bpp * n,
                               space: rgb ? CGColorSpaceCreateDeviceRGB() : CGColorSpaceCreateDeviceGray(),
                               bitmapInfo: .init(rawValue: CGImageAlphaInfo.none.rawValue),
                               provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        return UIImage(cgImage: cg)
    }
}
