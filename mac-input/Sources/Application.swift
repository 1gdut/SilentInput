import AppKit
import Carbon
import InputMethodKit

final class Application: NSObject, NSApplicationDelegate, NSMenuDelegate {
  static weak var shared: Application?
  let hub: Hub
  let rightOption = RightOption()
  private var server: IMKServer?
  private var item: NSStatusItem?
  private lazy var pairing = PairingPanel()
  private(set) var editing = false
  private var editor: Editor?
  private lazy var preferences = Preferences(hub: hub)
  #if VERIFICATION
    var testEditor: Editor? { editor }
  #endif

  init(hub: Hub) {
    self.hub = hub
    super.init()
  }

  func applicationDidFinishLaunching(_ notification: Notification) {
    Self.shared = self
    hub.shortcut = Shortcut.load(.standard)
    hub.protectSelection = UserDefaults.standard.bool(forKey: Hub.selectionPreference)
    hub.learning.enabled = UserDefaults.standard.bool(forKey: EditLearning.preference)
    if let name = Bundle.main.object(forInfoDictionaryKey: "InputMethodConnectionName") as? String,
      let id = Bundle.main.bundleIdentifier
    {
      server = IMKServer(name: name, bundleIdentifier: id)
    }
    rightOption.start(hub)
    #if RIME_TRIAL
      if RimeRuntime.shared.ready {
        // Initialize only. Word preferences are still updated on the IMK thread.
        DispatchQueue.global(qos: .userInitiated).async { _ = PinyinLexicon.shared }
      } else {
        _ = PinyinLexicon.shared
      }
    #else
      _ = PinyinLexicon.shared
    #endif
    buildMenus()
    NSApp.servicesProvider = self
    pairing.onClose = { [weak self] in self?.hub.disconnect() }
    hub.refresh = { [weak self] in self?.refresh() }
    refresh()
  }

  func applicationWillTerminate(_ notification: Notification) {
    rightOption.stop()
    #if RIME_TRIAL
      RimeRuntime.shared.stop()
    #endif
    editor?.cancel()
    hub.disconnect()
    NSApp.servicesProvider = nil
  }

  func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool
  {
    // macOS can send reopen on ordinary input source selection. Opening settings
    // here would steal the insertion point just before the first shortcut.
    return false
  }

  private func buildMenus() {
    let bar = NSMenu()
    let app = NSMenu()
    let edit = NSMenu()
    bar.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = app
    bar.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = edit
    app.addItem(
      withTitle: "退出 SilentInput", action: #selector(NSApplication.terminate(_:)),
      keyEquivalent: "q")
    edit.title = "编辑"
    for (label, sel, key) in [
      ("撤销", "undo:", "z"), ("重做", "redo:", "Z"), ("剪切", "cut:", "x"),
      ("复制", "copy:", "c"), ("粘贴", "paste:", "v"), ("全选", "selectAll:", "a"),
    ] {
      edit.addItem(withTitle: label, action: NSSelectorFromString(sel), keyEquivalent: key)
    }
    NSApp.mainMenu = bar
    let menu = NSMenu()
    menu.delegate = self
    item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    item?.menu = menu
  }

  private func refresh() {
    rightOption.update()
    pairing.update(hub)
    item?.button?.title = (hub.link == .busy ? "● 无声 " : "无声 ") + hub.keyboard.rawValue
    item?.button?.toolTip =
      "SilentInput  ·  \(hub.keyboard.label)（轻按 Shift 切换）  ·  \(hub.status)  ·  \(hub.shortcut.label) 开始或停止"
  }

  func menuNeedsUpdate(_ menu: NSMenu) {
    menu.removeAllItems()
    menu.autoenablesItems = false
    @discardableResult func command(_ title: String, _ action: Selector?, enabled: Bool = true)
      -> NSMenuItem
    {
      let entry = menu.addItem(withTitle: title, action: action, keyEquivalent: "")
      entry.target = self
      entry.isEnabled = enabled
      return entry
    }
    command(hub.status, nil, enabled: false)
    if hub.link == .disconnected || hub.link == .failed {
      command("连接 iPhone…", #selector(connect), enabled: !editing)
    } else {
      command("断开并停止接收", #selector(disconnect))
    }
    let idle = !editing && !hub.occupied
    menu.addItem(.separator())
    command(
      hub.keyboard == .pinyin ? "切换到英文直输  ⇧" : "切换到中文拼音  ⇧",
      #selector(changeLanguage), enabled: idle && !hub.isArmed)
    command("设置…", #selector(showPreferences), enabled: idle)
    command("退出 SilentInput", #selector(quit), enabled: !editing && !hub.occupied)
  }

  @objc private func changeLanguage() { rightOption.switchLanguage(fromMenu: true) }
  @objc func showPreferences() {
    guard !editing, !hub.occupied else { return }
    preferences.show()
  }
  @objc private func connect() { hub.connect() }
  @objc private func disconnect() { hub.disconnect() }
  @objc private func quit() { NSApp.terminate(nil) }
  private func store(_ word: String?) {
    guard let word else { return }
    do { try hub.words.remember(word) } catch { wordError() }
  }
  private func wordError() {
    let alert = NSAlert()
    alert.messageText = "词库未更新"
    alert.informativeText = "请检查本机项目 data/private 的写入权限。"
    alert.runModal()
  }

  private func compose(service: Bool) -> Editor? {
    guard !editing, hub.link == .ready, !hub.occupied, !IsSecureEventInputEnabled() else {
      return nil
    }
    editing = true
    defer {
      editing = false
      editor = nil
    }
    let buffer = Editor(hub: hub, returnsText: service)
    editor = buffer
    buffer.run()
    return buffer
  }
  /// Return-only service. Never request text from the app or read the general pasteboard.
  @objc(silentInput:userData:error:)
  func silentInput(
    _ board: NSPasteboard, userData: String?, error: AutoreleasingUnsafeMutablePointer<NSString?>
  ) {
    guard Self.privateBoard(board) else {
      error.pointee = "请从应用的服务菜单进入"
      return
    }
    guard let buffer = compose(service: true) else {
      error.pointee = "请先在菜单栏「无声」连接 iPhone，并结束其他输入。"
      return
    }
    guard let value = buffer.result else {
      error.pointee = "已取消，本次没有写入。"
      return
    }
    guard Self.deliver(value, to: board) else {
      error.pointee = "未能返回本次输入。"
      return
    }
    store(buffer.learned)
  }
  static func privateBoard(_ board: NSPasteboard) -> Bool {
    ![NSPasteboard.Name.general, .find, .drag, .font, .ruler].contains(board.name)
  }
  static func deliver(_ value: String, to board: NSPasteboard) -> Bool {
    guard privateBoard(board), Editor.allowed(value) else { return false }
    board.clearContents()
    return board.setString(value, forType: .string)
  }
}

#if !VERIFICATION && !KEYBOARD_PROBE
  @main
  enum Main {
    static func main() {
      umask(0o077)
      signal(SIGPIPE, SIG_IGN)
      guard let workspace = Workspace.bundled() else { return }
      let app = NSApplication.shared
      app.setActivationPolicy(.accessory)
      let delegate = Application(
        hub: Hub(EnginePipe(workspace), WordBook(path: workspace.dictionary)))
      app.delegate = delegate
      withExtendedLifetime(delegate) { app.run() }
    }
  }
#endif
