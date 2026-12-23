import Foundation

// Use the production phone encoder. The fixture contains tracking loss, a skipped
// sequence number, and an image without a corresponding depth capture.
let first = SI02PacketEncoder.encode(seqID: 1, timestamp: 100, tracked: false)
var rgb = Data(repeating: 64, count: 3 * 128 * 128)
rgb[0] = 255
rgb[1] = 128
var depth = Data()
for pixel in 0..<(128 * 128) {
    depth.appendLE((pixel == 0 ? Float16.nan : Float16(400.5)).bitPattern)
}
let ids: [UInt16] = [4, 800, 1201]
let vertices: [SIMD3<Float>] = [[0.125, 0.25, -0.5], [0, 0.5, 0.25], [0.125, 0.25, -0.5]]
let full = SI02PacketEncoder.encode(
    seqID: 2, timestamp: 100.02, depthTimestamp: 100.017, tracked: true,
    mouth: Data(repeating: 171, count: 128 * 128), lowerRGB: rgb, depth: depth,
    meshIDs: ids, vertices: vertices
)
let late = SI02PacketEncoder.encode(
    seqID: 4, timestamp: 100.06, tracked: true,
    mouth: Data(repeating: 25, count: 128 * 128), meshIDs: ids, vertices: vertices
)
for packet in [first, full, late] {
    var archive = Data()
    archive.appendLE(UInt32(packet.count))
    archive.append(packet)
    FileHandle.standardOutput.write(archive)
}

#if canImport(Darwin)
// Exercise the same WebSocket stack and normalClosure behavior used by the app.
if CommandLine.arguments.count == 2 {
    let url = URL(string: CommandLine.arguments[1])!
    let ws = URLSession.shared.webSocketTask(with: url)
    ws.resume()
    try await ws.send(.string("SI02 012345"))
    guard case .string("SI02 OK") = try await ws.receive() else {
        fatalError("unpaired")
    }
    for packet in [first, full, late] {
        try await ws.send(.data(packet))
    }
    ws.cancel(with: .normalClosure, reason: nil)
    try await Task.sleep(nanoseconds: 150_000_000)
}
#endif
