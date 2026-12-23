import Foundation

/// One message per AR frame. See shared-protocol/protocol_spec.md.
/// The same encoder runs in the Mac interoperability test.
enum SI02PacketEncoder {
    static func encode(
        seqID: UInt32, timestamp: Double, depthTimestamp: Double = 0, tracked: Bool,
        mouth: Data? = nil, lowerRGB: Data? = nil, depth: Data? = nil,
        meshIDs: [UInt16] = [], vertices: [SIMD3<Float>] = []
    ) -> Data {
        let pixels = 128 * 128
        precondition(meshIDs.count == vertices.count && vertices.count <= 4096)
        precondition(mouth == nil || mouth?.count == pixels)
        precondition(lowerRGB == nil || lowerRGB?.count == pixels * 3)
        precondition(depth == nil || (depth?.count == pixels * 2 && depthTimestamp > 0))

        var flags: UInt16 = tracked ? 1 : 0
        if mouth != nil { flags |= 2 }
        if lowerRGB != nil { flags |= 4 }
        if depth != nil { flags |= 8 }
        if !vertices.isEmpty { flags |= 16 }
        precondition(tracked || flags == 0)

        var data = Data(capacity: 28 + (mouth?.count ?? 0) + (lowerRGB?.count ?? 0)
                        + (depth?.count ?? 0) + vertices.count * 8)
        data.append(contentsOf: "SI02".utf8)
        data.appendLE(seqID)
        data.appendLE(timestamp.bitPattern)
        data.appendLE(depth == nil ? UInt64.zero : depthTimestamp.bitPattern)
        data.appendLE(flags)
        data.appendLE(UInt16(vertices.count))
        if let mouth { data.append(mouth) }
        if let lowerRGB { data.append(lowerRGB) }
        if let depth { data.append(depth) }
        if !vertices.isEmpty {
            var words = [UInt16]()
            words.reserveCapacity(4 * vertices.count)
            for id in meshIDs { words.append(id.littleEndian) }
            for v in vertices {
                words.append(Float16(v.x).bitPattern.littleEndian)
                words.append(Float16(v.y).bitPattern.littleEndian)
                words.append(Float16(v.z).bitPattern.littleEndian)
            }
            words.withUnsafeBytes { data.append(contentsOf: $0) }
        }
        return data
    }
}

extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ number: T) {
        var value = number.littleEndian
        Swift.withUnsafeBytes(of: &value) { append(contentsOf: $0) }
    }
}
