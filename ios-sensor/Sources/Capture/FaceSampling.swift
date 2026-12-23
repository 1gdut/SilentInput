import Foundation
import simd

/// Stable vertex IDs. ARKit deforms the same topology each frame. Locate
/// the inner lip contour once from boundary edges (other holes are eyes).
struct FaceTopology {
    private let lip: [Int]
    private let fallback: Int
    private let count: Int
    let ids: [UInt16]

    init?(vertices: [SIMD3<Float>], triangles: [Int16], eyes: SIMD3<Float>) {
        guard !vertices.isEmpty, vertices.count <= 4096 else { return nil }
        count = vertices.count
        let chinY = vertices.map(\.y).min()!
        let estimate = SIMD3<Float>(eyes.x, eyes.y + 0.58 * (chinY - eyes.y), eyes.z + 0.018)
        fallback = vertices.indices.min {
            simd_distance_squared(vertices[$0], estimate) < simd_distance_squared(vertices[$1], estimate)
        }!
        lip = Self.contours(triangles).first { group in
            let pts = group.map { vertices[$0] }
            let c = pts.reduce(.zero, +) / Float(pts.count)
            let width = pts.map(\.x).max()! - pts.map(\.x).min()!
            return c.y < eyes.y - 0.024 && abs(c.x - eyes.x) < 0.018
                && (0.012...0.10).contains(width)
        } ?? []
        let subset = vertices.indices.filter { vertices[$0].y < eyes.y - 0.028 }
        guard !subset.isEmpty else { return nil }
        ids = subset.map(UInt16.init)
    }

    func mouthCenter(_ vertices: [SIMD3<Float>]) -> SIMD3<Float>? {
        guard vertices.count == count else { return nil }
        guard !lip.isEmpty else { return vertices[fallback] }
        return lip.reduce(SIMD3<Float>.zero) { $0 + vertices[$1] } / Float(lip.count)
    }

    private static func contours(_ triangles: [Int16]) -> [[Int]] {
        struct Edge: Hashable {
            let lo, hi: Int
        }
        var edges = Set<Edge>()
        for start in stride(from: 0, to: triangles.count - 2, by: 3) {
            for i in 0..<3 {
                let a = Int(triangles[start + i])
                let b = Int(triangles[start + ((i + 1) % 3)])
                let edge = Edge(lo: min(a, b), hi: max(a, b))
                if !edges.insert(edge).inserted { edges.remove(edge) }
            }
        }
        var adjacency = [Int: [Int]]()
        for e in edges {
            adjacency[e.lo, default: []].append(e.hi)
            adjacency[e.hi, default: []].append(e.lo)
        }
        var result = [[Int]]()
        while let next = adjacency.keys.min() {
            var pending = [next]
            var group = [Int]()
            while let i = pending.popLast() {
                guard let neighbors = adjacency.removeValue(forKey: i) else { continue }
                pending += neighbors
                group.append(i)
            }
            result.append(group.sorted())
        }
        return result
    }
}

/// Map each pixel centre in a canonical, upright crop to the original
/// sensor buffer. One normalized map drives both color and metric depth.
struct SensorCrop {
    static let side = 128
    static let pixels = side * side
    private let origin, column, row: SIMD2<Float>

    init?(center: SIMD2<Float>, right: SIMD2<Float>, down: SIMD2<Float>) {
        let halfX = right - center
        let halfY = down - center
        let determinant = abs(halfX.x * halfY.y - halfX.y * halfY.x)
        guard determinant > 0.0001, determinant.isFinite else { return nil }
        // Reject truncated crops instead of shifting or edge-padding the mouth.
        for corner in [center - halfX - halfY, center + halfX - halfY,
                       center - halfX + halfY, center + halfX + halfY] {
            guard (0...1).contains(corner.x), (0...1).contains(corner.y) else { return nil }
        }
        column = halfX * (2 / Float(Self.side))
        row = halfY * (2 / Float(Self.side))
        origin = center - halfX - halfY + (row + column) * 0.5
    }

    @inline(__always)
    private func sample(width: Int, height: Int, _ pixel: (Int, Int, Int) -> Void) {
        let shape = SIMD2<Float>(Float(width), Float(height))
        for y in 0..<Self.side {
            let offset = origin + row * Float(y)
            for x in 0..<Self.side {
                let p = (offset + column * Float(x)) * shape
                pixel(y * Self.side + x, min(width - 1, max(0, Int(p.x))),
                      min(height - 1, max(0, Int(p.y))))
            }
        }
    }

    /// ARFrame supplies full-range 4:2:0 bi-planar BT.601.
    func color(width: Int, height: Int, y: UnsafePointer<UInt8>, yStride: Int,
               uv: UnsafePointer<UInt8>? = nil, uvStride: Int = 0) -> Data {
        var output = Data(count: Self.pixels * (uv == nil ? 1 : 3))
        output.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            let out = bytes.bindMemory(to: UInt8.self)
            sample(width: width, height: height) { i, sx, sy in
                let luma = y[sy * yStride + sx]
                guard let uv else { out[i] = luma; return }
                let ci = (sy / 2) * uvStride + (sx / 2) * 2
                let cb = Int(uv[ci]) - 128
                let cr = Int(uv[ci + 1]) - 128
                let base = Int(luma) * 256 + 128
                out[i * 3] = UInt8(clamping: (base + 359 * cr) >> 8)
                out[i * 3 + 1] = UInt8(clamping: (base - 88 * cb - 183 * cr) >> 8)
                out[i * 3 + 2] = UInt8(clamping: (base + 454 * cb) >> 8)
            }
        }
        return output
    }

    /// Keep holes as NaN. Nearest-neighbor sampling avoids interpolating
    /// through depth discontinuities or inventing values inside holes.
    func depth(width: Int, height: Int, meters: UnsafePointer<Float>, stride: Int) -> Data {
        var output = Data(count: Self.pixels * 2)
        output.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            let out = bytes.bindMemory(to: UInt16.self)
            sample(width: width, height: height) { i, sx, sy in
                let z = meters[sy * stride + sx] * 1000
                let value: Float16 = z > 0 && z <= 65504 ? Float16(z) : .nan
                out[i] = value.bitPattern.littleEndian
            }
        }
        return output
    }
}
