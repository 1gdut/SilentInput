import Foundation
import Combine

struct CalibrationInvite: Equatable {
    let url: URL
    let token: String
    var dictation = false

    init?(address: String, pin: String) {
        guard let url = PrivateEndpoint.parse(address), PrivateEndpoint.validPIN(pin) else { return nil }
        self.url = url
        token = pin
        dictation = true
    }

    init?(_ text: String) {
        let fields = text.split(separator: " ", omittingEmptySubsequences: false)
        guard fields.count == 3, fields[0] == "SI02-CAL" || fields[0] == "SI02-INPUT",
              let url = PrivateEndpoint.parse(String(fields[1])),
              let host = url.host, let port = url.port,
              fields[1] == "\(host):\(port)",
              fields[2].utf8.count == 32,
              fields[2].utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
        else { return nil }
        self.url = url
        token = String(fields[2])
        dictation = fields[0] == "SI02-INPUT"
    }
}

/// Keep the camera local while the Mac is idle or reviewing a take.
/// Explicit user consent is required for every new invitation.
@MainActor
final class CalibrationLink: ObservableObject {
    enum State { case idle, connecting, ready, recording, draining, waiting, retrying }
    @Published private(set) var state = State.idle
    @Published private(set) var invite: CalibrationInvite?
    @Published private(set) var message = ""
    private var socket: URLSessionWebSocketTask?
    private var timer: Task<Void, Never>?
    private var reconnect: Task<Void, Never>?
    private var pending = 0, retries = 0
    private var firstTime = 0.0, lastDisplay = 0.0, tracked = -100.0
    private var clock: Double { ProcessInfo.processInfo.systemUptime }
    private lazy var client: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.allowsCellularAccess = false
        config.connectionProxyDictionary = [:]
        config.httpCookieStorage = nil
        config.urlCache = nil
        return URLSession(configuration: config, delegate: NoRedirect(), delegateQueue: nil)
    }()

    func offer(_ ticket: CalibrationInvite) {
        guard state == .idle else { return }
        invite = ticket
        message = ""
    }

    func checkInbox() {
        guard state == .idle else { return }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("SilentInput.invite")
        guard let when = try? file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
              let text = try? String(contentsOf: file, encoding: .ascii),
              let ticket = CalibrationInvite(text) else { return }
        try? FileManager.default.removeItem(at: file)
        if abs(when.timeIntervalSinceNow) < 180 { offer(ticket) }
    }

    func connect() {
        guard state == .idle, invite != nil else { return }
        tracked = -100
        retries = 0
        open()
    }

    private func open() {
        guard let ticket = invite else { return }
        state = .connecting
        message = "正在连接 Mac…"
        let ws = client.webSocketTask(with: ticket.url)
        socket = ws
        ws.maximumMessageSize = 1024
        ws.resume()
        deadline(ws, seconds: 7)
        Task {
            do {
                let hello = ticket.dictation ? "SI02 INPUT " : "SI02 LINK "
                try await ws.send(.string(hello + ticket.token))
                let reply = try await ws.receive()
                guard socket === ws else { return }
                guard case .string("SI02 LINKED") = reply else {
                    disconnect("连接已过期，请在 Mac 重新连接。")
                    return
                }
                timer?.cancel()
                state = .ready
                message = ticket.dictation ? "待机 · 在 Mac 按输入快捷键开始" : "已连接 · 在 Mac 按空格录一句"
                while socket === ws {
                    let next = try await ws.receive()
                    guard socket === ws else { return }
                    guard case let .string(command) = next else {
                        disconnect("收到未知消息，请重新连接。")
                        return
                    }
                    switch command {
                    case "START" where state == .ready:
                        guard clock - tracked < 0.55 else {
                            message = ticket.dictation ? "请正对镜头，再按 Mac 输入快捷键" : "请先正对镜头，再按 Mac 空格键"
                            try await ws.send(.string("NOFACE"))
                            continue
                        }
                        try await ws.send(.string("BEGIN"))
                        guard socket === ws else { return }
                        pending = 0
                        firstTime = clock
                        lastDisplay = 0
                        state = .recording
                        if ticket.dictation {
                            message = "输入中 · 再按一次快捷键结束"
                        } else {
                            message = "录制中 · 6 秒后自动停止"
                            timer = Task {
                                try? await Task.sleep(for: .seconds(6))
                                if !Task.isCancelled, socket === ws { finish() }
                            }
                        }
                    case "STOP" where state == .recording:
                        finish()
                    case "STOP" where state == .draining || state == .waiting:
                        break // A stop can race the local deadline.
                    case "SAVED", "RETRY":
                        guard state == .waiting else {
                            disconnect("录制状态异常，请重新连接。")
                            return
                        }
                        timer?.cancel()
                        retries = 0
                        state = .ready
                        message = command == "SAVED" ? "本句已送达 · 请在 Mac 确认" : "请看 Mac 提示并重录"
                        if ticket.dictation { message = "待机 · 在 Mac 按输入快捷键开始下一段" }
                    default:
                        disconnect("录制状态异常，请重新连接。")
                        return
                    }
                }
            } catch {
                if socket === ws { failed(ws) }
            }
        }
    }

    func accept(_ data: Data) {
        if data.count >= 28 && data[24] & 3 == 3 { tracked = clock }
        guard state == .recording, let ws = socket else { return }
        let dictating = invite?.dictation == true
        if !dictating && clock - firstTime >= 6 { finish(); return }
        guard pending < 4 else { return }
        pending += 1
        ws.send(.data(data)) { [weak self, weak ws] error in
            DispatchQueue.main.async {
                guard let self, let ws, self.socket === ws else { return }
                self.pending -= 1
                if error != nil { self.failed(ws); return }
                if self.state == .draining && self.pending == 0 { self.finish() }
            }
        }
        if clock - lastDisplay > 0.2 {
            lastDisplay = clock
            message = dictating
                ? String(format: "输入中 · %.1f 秒 · 再按快捷键结束", clock - firstTime)
                : String(format: "录制中 · 剩余 %.1f 秒", max(0, 6 - (clock - firstTime)))
        }
    }

    func finish() {
        guard let ws = socket, state == .recording || state == .draining else { return }
        timer?.cancel()
        deadline(ws, seconds: 5)
        message = "正在等待 Mac 确认…"
        if pending > 0 { state = .draining; return }
        state = .waiting
        Task {
            do { try await ws.send(.string("END")) }
            catch { if socket === ws { failed(ws) } }
        }
    }

    private func deadline(_ ws: URLSessionWebSocketTask, seconds: Int) {
        timer = Task {
            try? await Task.sleep(for: .seconds(seconds))
            if !Task.isCancelled, socket === ws { failed(ws) }
        }
    }

    private func failed(_ ws: URLSessionWebSocketTask) {
        if ws.closeCode.rawValue == 1008 || ws.closeCode == .goingAway {
            disconnect("Mac 已停止接收或连接已过期，请重新连接。")
            return
        }
        if retries >= 2 {
            disconnect("未连上 Mac。请检查同一 Wi-Fi 和本地网络权限，或重新扫码。", keep: true)
            return
        }
        retries += 1
        disconnect("连接中断，正在重连…", keep: true)
        state = .retrying
        reconnect = Task {
            try? await Task.sleep(for: .seconds(retries))
            if !Task.isCancelled, state == .retrying { open() }
        }
    }

    func disconnect(_ note: String = "", keep: Bool = false) {
        timer?.cancel()
        reconnect?.cancel()
        socket?.cancel(with: .normalClosure, reason: nil)
        socket = nil
        state = .idle
        if !keep { invite = nil }
        message = note
    }
}
