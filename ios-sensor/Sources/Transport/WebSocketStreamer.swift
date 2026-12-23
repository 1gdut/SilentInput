import Foundation
import Combine

@MainActor
final class CaptureOutput: ObservableObject {
    enum State { case idle, pairing, streaming, finishing, saving }
    @Published private(set) var state = State.idle
    @Published private(set) var error: String?
    @Published private(set) var status = ""
    @Published private(set) var take: URL?

    private lazy var client: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.allowsCellularAccess = false
        config.connectionProxyDictionary = [:]
        config.httpCookieStorage = nil
        config.urlCache = nil
        return URLSession(configuration: config, delegate: NoRedirect(), delegateQueue: nil)
    }()
    private var connection: URLSessionWebSocketTask?
    private var timeout: Task<Void, Never>?
    private var pending = 0
    private var dropped = 0
    private var completed = 0
    private var startTime = 0.0
    private var lastDisplay = 0.0
    private var file: FileHandle?
    private let directory = URL.applicationSupportDirectory.appending(path: "PrivateTakes")
    private var fileURL: URL { directory.appending(path: "SilentInput.si02") }

    init() {
        if FileManager.default.fileExists(atPath: fileURL.path) { take = fileURL }
    }

    func connect(address: String, pin: String) {
        guard state == .idle else { return }
        guard let url = PrivateEndpoint.parse(address) else {
            error = "请输入 Mac 的局域网 IPv4 地址，例如 192.168.1.8:8765。"
            return
        }
        guard PrivateEndpoint.validPIN(pin) else {
            error = "请输入 Mac 显示的六位配对码。"
            return
        }
        state = .pairing
        error = nil
        status = ""
        let ws = client.webSocketTask(with: url)
        connection = ws
        ws.maximumMessageSize = 1024
        ws.resume()
        timeout = Task {
            try? await Task.sleep(for: .seconds(10))
            guard !Task.isCancelled, connection === ws, state == .pairing else { return }
            stop(reason: "连接超时。请检查 Mac 地址、同一 Wi-Fi 和本地网络权限。")
        }
        Task {
            do {
                try await ws.send(.string("SI02 " + pin))
                let response = try await ws.receive()
                guard connection === ws else { return }
                guard case .string("SI02 OK") = response else {
                    stop(reason: "配对失败，请确认 Mac 使用 SI02 接收器。")
                    return
                }
                timeout?.cancel()
                begin(.streaming)
                // Keep legacy one-shot clients below the strict 15 second limit.
                timeout = Task {
                    try? await Task.sleep(for: .seconds(url.port == 8766 ? 6 : 14))
                    if !Task.isCancelled, connection === ws, state == .streaming { stop() }
                }
                // The receiver sends no data after the acknowledgement.
                _ = try await ws.receive()
                if connection === ws { stop(reason: "Mac 已结束接收。") }
            } catch {
                if connection === ws {
                    switch ws.closeCode.rawValue {
                    case 1013: stop(reason: "请先在 Mac 确认上一句，或断开另一台手机。")
                    case 1008: stop(reason: "配对码不匹配，请查看当前接收窗口。")
                    case 1009: stop(reason: "本句超时，请准备好后再开始。")
                    default: stop(reason: state == .pairing ? "未连上 Mac，请检查接收窗口和同一 Wi-Fi。" : "与 Mac 的连接已断开。")
                    }
                }
            }
        }
    }

    func record() {
        guard state == .idle, take == nil else { return }
        do {
            var folder = directory
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            var attrs = URLResourceValues()
            attrs.isExcludedFromBackup = true
            try folder.setResourceValues(attrs)
            try Data().write(to: fileURL, options: [.withoutOverwriting, .completeFileProtection])
            file = try FileHandle(forWritingTo: fileURL)
            begin(.saving)
            timeout = Task {
                try? await Task.sleep(for: .seconds(15))
                if !Task.isCancelled && state == .saving { stop() }
            }
        } catch {
            if FileManager.default.fileExists(atPath: fileURL.path) { take = fileURL }
            self.error = "无法创建本机样本。\(error.localizedDescription)"
        }
    }

    func deleteTake() {
        guard let take else { return }
        do {
            try FileManager.default.removeItem(at: take)
            self.take = nil
            error = nil
            status = ""
        } catch { self.error = "无法删除样本。\(error.localizedDescription)" }
    }

    private func begin(_ state: State) {
        self.state = state
        error = nil
        pending = 0
        completed = 0
        dropped = 0
        startTime = ProcessInfo.processInfo.systemUptime
        lastDisplay = 0
        status = ""
    }

    func accept(_ data: Data) {
        if let file, state == .saving {
            do {
                var frame = Data(capacity: data.count + 4)
                frame.appendLE(UInt32(data.count))
                frame.append(data)
                try file.write(contentsOf: frame)
                completed += 1
            } catch {
                stop(reason: "样本写入失败。\(error.localizedDescription)")
                return
            }
        } else if let ws = connection, state == .streaming {
            // Keep latency bounded when the link stalls. The sequence gap is
            // visible on both devices rather than retained in a growing queue.
            if pending < 4 {
                pending += 1
                ws.send(.data(data)) { [weak self, weak ws] error in
                    DispatchQueue.main.async {
                        guard let self, let ws, self.connection === ws else { return }
                        self.pending -= 1
                        if error != nil {
                            self.stop(reason: "发送失败，请检查 Mac 接收状态。")
                        } else {
                            self.completed += 1
                            if self.state == .finishing && self.pending == 0 { self.stop() }
                        }
                    }
                }
            } else {
                dropped += 1
            }
        } else {
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        if now - lastDisplay > 0.25 {
            lastDisplay = now
            status = String(format: "%.1f 秒 · %d 帧", now - startTime, completed)
            if state == .streaming { status += " · 队列丢弃 \(dropped)" }
        }
    }

    func stop(reason: String? = nil) {
        guard state != .idle else { return }
        if reason == nil, state == .streaming, pending > 0 {
            // Stop accepting new frames. Drain queued sends before notifying
            // the receiver that it can finalize this take.
            state = .finishing
            timeout = Task {
                try? await Task.sleep(for: .seconds(2))
                if !Task.isCancelled && state == .finishing {
                    stop(reason: "等待发送超时，本次采集可能不完整。")
                }
            }
            return
        }
        timeout?.cancel()
        timeout = nil
        error = reason
        connection?.cancel(with: reason == nil ? .normalClosure : .goingAway, reason: nil)
        connection = nil
        if let file {
            do { try file.close() }
            catch { self.error = "样本未完整保存。\(error.localizedDescription)" }
            self.file = nil
            take = fileURL
            status = "本机已写入 \(completed) 帧"
        } else if state == .streaming || state == .finishing {
            status = "发出 \(completed) 帧 · 队列丢弃 \(dropped)"
        } else {
            status = ""
        }
        state = .idle
    }
}
