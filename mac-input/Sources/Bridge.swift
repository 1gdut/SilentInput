import AppKit

struct Workspace {
  let root: URL
  var python: URL { root.appendingPathComponent("ml-engine/.venv/bin/python") }
  var engine: URL {
    #if PREPARED_INPUT
      root.appendingPathComponent("ml-engine/ime_prepared.py")
    #else
      root.appendingPathComponent("ml-engine/ime_engine.py")
    #endif
  }
  var dictionary: URL {
    #if RIME_TRIAL
      root.appendingPathComponent("data/private/ime-rime-trial-words.json")
    #else
      root.appendingPathComponent("data/private/ime-words.json")
    #endif
  }

  static func bundled() -> Workspace? {
    guard let file = Bundle.main.url(forResource: "workspace", withExtension: "txt"),
      let value = try? String(contentsOf: file, encoding: .utf8)
        .trimmingCharacters(in: .newlines), value.hasPrefix("/")
    else { return nil }
    return Workspace(root: URL(fileURLWithPath: value, isDirectory: true))
  }
}

protocol EngineLink: AnyObject {
  var output: ((Event) -> Void)? { get set }
  func launch() throws
  func send(_ command: Command)
  func close()
}

/// A line-framed anonymous pipe. Only operation names and random request IDs travel to Python.
final class EnginePipe: EngineLink {
  let workspace: Workspace
  var output: ((Event) -> Void)?
  private var task: Process?
  private var input: FileHandle?
  private var stream: FileHandle?
  private var bytes = Data()
  private let limit = 512 * 1024  // Up to 12 segments of 108 complete sentences + a suggestion.
  #if VERIFICATION
    var loopback = false
  #endif

  init(_ workspace: Workspace) { self.workspace = workspace }

  func launch() throws {
    if task != nil { return }
    let process = Process()
    let upstream = Pipe()
    let downstream = Pipe()
    process.executableURL = workspace.python
    process.arguments = ["-I", "-u", workspace.engine.path, "--punctuation"]
    #if KEYBOARD_PROBE
      process.arguments?.append("--loopback")
    #elseif VERIFICATION
      if loopback { process.arguments?.append("--loopback") }
    #endif
    process.currentDirectoryURL = workspace.engine.deletingLastPathComponent()
    var env = ProcessInfo.processInfo.environment
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    process.environment = env
    process.standardInput = upstream
    process.standardOutput = downstream
    process.standardError = FileHandle.nullDevice
    try process.run()
    task = process
    input = upstream.fileHandleForWriting
    stream = downstream.fileHandleForReading
    stream?.readabilityHandler = { [weak self, weak process] file in
      let data = file.availableData
      if data.isEmpty { file.readabilityHandler = nil }
      // NSServices runs in a nested modal loop.
      RunLoop.main.perform(inModes: [.common, .modalPanel]) { [weak self, weak process] in
        guard let self, let process, self.task === process else { return }
        self.receive(data)
      }
    }
    send(Command(op: "listen"))
  }

  private func receive(_ data: Data) {
    guard !data.isEmpty else {
      failed()
      return
    }
    bytes.append(data)
    while let index = bytes.firstIndex(of: 10) {
      let line = bytes[..<index]
      guard line.count < limit, let message = try? JSONDecoder().decode(Event.self, from: line)
      else {
        failed()
        return
      }
      bytes.removeSubrange(...index)
      output?(message)
    }
    if bytes.count >= limit { failed() }
  }

  func send(_ command: Command) {
    guard let input, let data = try? JSONEncoder().encode(command) else { return }
    do { try input.write(contentsOf: data + Data([10])) } catch { failed() }
  }

  private func failed() {
    close()
    output?(Event(kind: "error", id: nil, ticket: nil, code: "process", pieces: nil))
  }

  func close() {
    guard let child = task else { return }
    task = nil
    stream?.readabilityHandler = nil
    try? input?.write(contentsOf: Data("{\"op\":\"quit\"}\n".utf8))
    try? input?.close()
    try? stream?.close()
    input = nil
    stream = nil
    bytes.removeAll()
    DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 12) {
      if child.isRunning { child.terminate() }
    }
  }
  deinit { close() }
}

protocol InputOwner: AnyObject {
  func didChange(_ state: Session)
  func interrupted(_ message: String)
  func motion(_ level: Int)
}

extension InputOwner {
  func motion(_ level: Int) {}
}

/// Only the originating UI can use or cancel its draft. There is no background dictation.
final class Hub {
  enum Link: Equatable { case disconnected, loading, pairing, ready, busy, failed }
  let words: WordBook
  let events = InputEvents()
  let learning: EditLearning
  let engine: EngineLink
  private(set) var link: Link = .disconnected
  private(set) var ticket: String?
  private(set) var state = Session()
  private weak var owner: InputOwner?
  private var limit: Timer?
  var refresh: (() -> Void)?
  var occupied: Bool { state.active }
  var shortcut: Shortcut = .standard
  static let selectionPreference = "ProtectSelectedWord.generic.v1"
  var protectSelection = false
  private(set) var keyboard: KeyboardLanguage = .pinyin

  @discardableResult
  func switchKeyboard() -> Bool {
    guard !occupied, !isArmed else { return false }
    keyboard = keyboard == .pinyin ? .english : .pinyin
    refresh?()
    return true
  }
  private weak var waiting: InputFlow?
  var isArmed: Bool { waiting != nil }

  // Pairing is user initiated. Bind a cold start to the editor that requested it.
  func prepare(_ sender: InputFlow) {
    guard waiting == nil, !occupied else { return }
    waiting = sender
    if link == .failed || link == .disconnected { connect() } else { refresh?() }
  }
  func isPreparing(_ sender: InputFlow) -> Bool { waiting === sender }
  func cancelPreparation(_ sender: InputFlow) {
    guard waiting === sender else { return }
    waiting = nil
    if link == .loading || link == .pairing { disconnect() }
  }

  init(_ engine: EngineLink, _ words: WordBook) {
    self.words = words
    learning = EditLearning(words, events: events)
    self.engine = engine
    engine.output = { [weak self] in self?.receive($0) }
  }
  var status: String {
    switch link {
    case .disconnected: return "尚未连接 iPhone"
    case .loading: return "正在加载本机模型…"
    case .pairing: return "等待 iPhone 扫码"
    case .ready: return occupied ? "正在校对" : "iPhone 已连接"
    case .busy: return "正在处理本次输入"
    case .failed: return "接收失败，请检查本机配置后重连"
    }
  }

  func connect() {
    guard link == .disconnected || link == .failed else { return }
    link = .loading
    refresh?()
    do { try engine.launch() } catch { disconnect(failed: true) }
  }

  func disconnect(failed: Bool = false) {
    events.send(.disconnected)
    let target = owner
    release()
    let waitingOwner = waiting
    waiting = nil
    waitingOwner?.interrupted(failed ? "无法连接 iPhone" : "连接已取消")
    ticket = nil
    link = failed ? .failed : .disconnected
    engine.close()
    target?.interrupted(status)
    refresh?()
  }

  func owns(_ sender: InputOwner) -> Bool { owner === sender && occupied }

  @discardableResult func begin(_ sender: InputOwner, direct: Bool = false) -> Bool {
    guard link == .ready, !occupied else { return false }
    guard let cmd = state.begin(direct: direct) else { return false }
    events.send(.started)
    owner = sender
    link = .busy
    let timer = Timer(timeInterval: 110, repeats: false) { [weak self] _ in
      guard let self else { return }
      let target = self.owner
      self.abandon()
      target?.interrupted("已超时，本次未写入")
    }
    limit = timer
    RunLoop.main.add(timer, forMode: .common)
    RunLoop.main.add(timer, forMode: .modalPanel)
    sender.didChange(state)
    refresh?()
    if owns(sender) { engine.send(cmd) }
    return owns(sender)
  }

  func stop(_ sender: InputOwner) {
    guard owns(sender), let cmd = state.stop() else { return }
    engine.send(cmd)
    if owns(sender) { sender.didChange(state) }
  }

  func split(_ sender: InputOwner) {
    guard owns(sender), state.phase == .recording else { return }
    engine.send(Command(op: "split", id: state.id))
  }

  func choose(_ n: Int, by sender: InputOwner) {
    if n == 4 {
      if owns(sender), let word = state.draft?.shortcut(words.terms) {
        choose(word.option, by: sender)
      }
      return
    }
    guard owns(sender), state.select(n) else { return }
    sender.didChange(state)
  }
  func choose(_ option: Alternative, by sender: InputOwner) {
    guard owns(sender), state.selectAt(option.part, option.index) else { return }
    sender.didChange(state)
  }
  func turn(_ step: Int, by sender: InputOwner) {
    guard owns(sender), state.draft != nil else { return }
    state.turn(step)
    sender.didChange(state)
  }
  func move(_ n: Int, by sender: InputOwner) {
    guard owns(sender), state.draft != nil else { return }
    state.move(n)
    sender.didChange(state)
  }

  func take(_ sender: InputOwner) -> Draft? {
    guard owns(sender), state.phase == .reviewing, let draft = state.draft else { return nil }
    release()
    refresh?()
    return draft
  }

  func cancel(_ sender: InputOwner) {
    if owns(sender) { abandon() }
  }

  private func abandon() {
    let cmd = state.cancel()
    release()
    if let cmd { engine.send(cmd) }
    refresh?()
  }
  private func release() {
    owner = nil
    limit?.invalidate()
    limit = nil
    state.reset()
  }

  private func receive(_ event: Event) {
    switch event.kind {
    case "motion":
      // Never re-render the panel or query the editor at the sensor frame rate.
      guard state.phase == .recording, let id = state.id, event.id == id,
        let level = event.level, (0...100).contains(level)
      else { return }
      owner?.motion(level)
      return
    case "invite":
      guard link == .loading, let value = event.ticket, value.hasPrefix("SI02-INPUT "),
        value.utf8.count <= 256
      else {
        disconnect(failed: true)
        return
      }
      ticket = value
      link = .pairing
    case "ready":
      guard link != .disconnected, link != .failed else { return }
      ticket = nil
      link = .ready
      if let sender = waiting {
        waiting = nil
        sender.paired()
      }
    case "offline", "error":
      disconnect(failed: event.kind == "error")
      return
    default:
      guard state.accept(event) else { return }
      if !occupied {
        let target = owner
        release()
        target?.interrupted("未收到有效口型，请重试")
      } else if let owner {
        owner.didChange(state)
      } else {
        abandon()
      }
    }
    refresh?()
  }
}
