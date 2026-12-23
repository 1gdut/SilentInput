import Foundation
import simd

// A rotated, padded bi-planar sensor and a half-resolution depth map. Store
// the same asymmetric pattern in all planes and reconstruct the upright crop.
func testSampling() {
    let crop = SensorCrop(center: [0.5, 0.5], right: [0.5, 0], down: [1, 0.5])!
    let width = 256, yStride = 272, uvStride = 288, depthStride = 148
    var y = [UInt8](repeating: 0, count: width * yStride)
    var uv = [UInt8](repeating: 0, count: 128 * uvStride)
    var depth = [Float](repeating: -1, count: 128 * depthStride)
    func pattern(_ x: Int, _ y: Int) -> UInt8 { UInt8(1 + (x + 3 * y) % 200) }
    for sy in 0..<128 {
        for sx in 0..<128 {
            let luma = pattern(127 - sy, sx)
            for row in 0...1 {
                for col in 0...1 {
                    y[(2 * sy + row) * yStride + 2 * sx + col] = luma
                }
            }
            uv[sy * uvStride + 2 * sx] = 128
            uv[sy * uvStride + 2 * sx + 1] = 128
            depth[sy * depthStride + sx] = (Float(luma) + 300) / 1000
        }
    }
    depth[0] = .nan
    depth[1] = .infinity
    depth[2] = 0
    depth[3] = -0.1
    let gray = crop.color(width: width, height: width, y: y, yStride: yStride)
    let rgb = crop.color(width: width, height: width, y: y, yStride: yStride,
                         uv: uv, uvStride: uvStride)
    let z = crop.depth(width: 128, height: 128, meters: depth, stride: depthStride)
    precondition(gray.count == 16384 && rgb.count == 49152 && z.count == 32768)
    z.withUnsafeBytes { bytes in
        let data = bytes.bindMemory(to: Float16.self)
        for i in 0..<16384 {
            let x = i % 128, y = i / 128
            let v = pattern(x, y)
            precondition(gray[i] == v)
            precondition(rgb[i * 3] == v && rgb[i * 3 + 1] == v && rgb[i * 3 + 2] == v)
            if x == 127 && y < 4 { precondition(data[i].isNaN) }
            else { precondition(data[i] == Float16(v) + 300) }
        }
    }
    // Known saturated red patch catches Cb/Cr or RGB channel swaps.
    y = [UInt8](repeating: 76, count: y.count)
    for i in stride(from: 0, to: uv.count, by: 2) { uv[i] = 85; uv[i + 1] = 255 }
    let red = crop.color(width: width, height: width, y: y, yStride: yStride,
                         uv: uv, uvStride: uvStride)
    precondition(red[0] > 250 && red[1] <= 1 && red[2] <= 1)
    precondition(SensorCrop(center: [0.1, 0.3], right: [0.6, 0.3], down: [0.1, 0.8]) == nil)
    precondition(SensorCrop(center: [0.4, 0.4], right: [0.4, 0.5], down: [0.4, 0.7]) == nil)
}

func testMesh() {
    // Two connected rings. Outer perimeter is too wide to be the mouth.
    var vertices: [SIMD3<Float>] = [
        [-0.07,  0.02, 0], [0.07,  0.02, 0], [0.07, -0.1, 0], [-0.07, -0.1, 0],
        [-0.02, -0.05, 0], [0.02, -0.05, 0], [0.02, -0.07, 0], [-0.02, -0.07, 0]
    ]
    let triangles: [Int16] = [0, 1, 4, 1, 5, 4, 1, 2, 5, 2, 6, 5,
                              2, 3, 6, 3, 7, 6, 3, 0, 7, 0, 4, 7]
    let topology = FaceTopology(vertices: vertices, triangles: triangles, eyes: .zero)!
    precondition(topology.ids == [2, 3, 4, 5, 6, 7])
    precondition(abs(topology.mouthCenter(vertices)!.y + 0.06) < 1e-6)
    vertices[3].y = 0.04
    vertices[6].y -= 0.02
    vertices[7].y -= 0.02
    precondition(topology.ids == [2, 3, 4, 5, 6, 7])
    precondition(abs(topology.mouthCenter(vertices)!.y + 0.07) < 1e-6)
    precondition(topology.mouthCenter([]) == nil)
}

func testEndpoint() {
    precondition(PrivateEndpoint.parse(" 192.168.1.2 ")?.absoluteString == "ws://192.168.1.2:8765/")
    precondition(PrivateEndpoint.parse("ws://10.5.0.2:1000/")?.port == 1000)
    precondition(PrivateEndpoint.parse("172.31.255.1") != nil)
    for bad in ["8.8.8.8", "172.32.0.1", "169.254.1.1", "127.0.0.1", "010.1.1.1",
                "10.2.3.4:-1", "10.2.3.4:65536", "10.2.3.4:0", "10.2.3.4@8.8.8.8",
                "10.2.3.4.example.org", "10.2.3.4?token=1", "10.2.3.4/path", "::1"] {
        precondition(PrivateEndpoint.parse(bad) == nil)
    }
    precondition(PrivateEndpoint.validPIN("000123"))
    for bad in ["12345", "１２３４５６", " 12345", "1234567"] {
        precondition(!PrivateEndpoint.validPIN(bad))
    }
}

testSampling()
testMesh()
testEndpoint()
let lost = SI02PacketEncoder.encode(seqID: 7, timestamp: 1.5, tracked: false)
precondition(lost.count == 28 && lost[4] == 7 && lost[24...27].allSatisfy { $0 == 0 })
print("PASS: upright crop, stride, RGB channels, depth alignment and holes, mesh, tracking loss, LAN and PIN")
