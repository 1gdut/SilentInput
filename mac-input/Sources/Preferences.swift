import AppKit

/// Only intercept a shortcut while this settings window is key and its recorder is armed.
final class SettingsPanel: NSPanel {
  var capture: ((NSEvent) -> Bool)?
  override var canBecomeKey: Bool { true }
  override func sendEvent(_ event: NSEvent) {
    if (event.type == .keyDown || event.type == .flagsChanged) && capture?(event) == true { return }
    super.sendEvent(event)
  }
}

final class Preferences: NSObject, NSWindowDelegate, NSTableViewDataSource, NSTableViewDelegate,
  NSTextFieldDelegate
{
  let panel = SettingsPanel(
    contentRect: NSRect(x: 0, y: 0, width: 478, height: 596),
    styleMask: [.titled, .closable], backing: .buffered, defer: false)
  private let hub: Hub
  private let defaults: UserDefaults
  private let record = NSButton()
  private let note = Look.label("", 12, .regular, .secondaryLabelColor)
  private let count = Look.label("", 12, .regular, .secondaryLabelColor)
  private let word = NSTextField()
  private let add = NSButton()
  private let table = NSTableView()
  private let protect = NSButton(
    checkboxWithTitle: "拼音改字时保护选中的短词", target: nil, action: nil)
  private let learn = NSButton(checkboxWithTitle: "从日常改字中学习", target: nil, action: nil)
  private let empty = Look.label("还没有常用词", 13, .regular, .tertiaryLabelColor)
  private var capturing = false
  private var modifierTap = ModifierTap()
  private let body = Canvas()

  init(hub: Hub, defaults: UserDefaults = .standard) {
    self.hub = hub
    self.defaults = defaults
    super.init()
    panel.title = "SilentInput 设置"
    panel.isReleasedWhenClosed = false
    panel.isRestorable = false
    panel.hidesOnDeactivate = false
    panel.delegate = self
    panel.capture = { [weak self] event in self?.receive(event) ?? false }
    body.frame = panel.contentView!.bounds
    panel.contentView = body

    body.put(Look.label("无声输入", 19, .semibold), 22, 18, 320, 27)
    body.put(
      Look.label("轻按一次开始，再按一次写入。选中错字直接打拼音。", 13, .regular, .secondaryLabelColor), 22, 49, 430, 20)
    body.put(Look.label("开始与停止", 13, .medium), 22, 86, 145, 22)
    button(record, "", #selector(captureKey), 179, 80, 183)
    button(NSButton(), "恢复默认", #selector(reset), 365, 80, 94)
    body.put(note, 22, 118, 433, 21)
    let line = NSBox()
    line.boxType = .separator
    body.put(line, 22, 154, 434, 1)
    body.put(Look.label("常用词", 15, .semibold), 22, 172, 170, 23)
    count.alignment = .right
    body.put(count, 308, 173, 147, 20)
    word.placeholderString = "添加人名或常用词（1–8 个汉字）"
    word.target = self
    word.action = #selector(addWord)
    word.delegate = self
    word.isAutomaticTextCompletionEnabled = false
    word.allowsEditingTextAttributes = false
    word.lineBreakMode = .byTruncatingTail
    body.put(word, 23, 206, 335, 25)
    button(add, "添加", #selector(addWord), 365, 202, 94)
    add.bezelColor = Look.mint

    let scroll = NSScrollView()
    scroll.borderType = .bezelBorder
    scroll.hasVerticalScroller = true
    scroll.autohidesScrollers = true
    table.headerView = nil
    table.rowHeight = 28
    table.style = .fullWidth
    table.allowsEmptySelection = true
    table.columnAutoresizingStyle = .lastColumnOnlyAutoresizingStyle
    let column = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("entry"))
    column.width = 416
    table.addTableColumn(column)
    table.dataSource = self
    table.delegate = self
    scroll.documentView = table
    body.put(scroll, 23, 241, 432, 134)
    empty.alignment = .center
    body.put(empty, 52, 292, 374, 24)
    let detail = Look.label("输入时优先选择包含常用词的同音候选。词库仅在本机保存。", 12, .regular, .secondaryLabelColor)
    body.put(detail, 22, 382, 433, 22)
    let divider = NSBox()
    divider.boxType = .separator
    body.put(divider, 22, 418, 434, 1)
    learn.target = self
    learn.action = #selector(toggleLearning)
    body.put(learn, 22, 432, 320, 23)
    let privacy = Look.label(
      "只在刚写入的句子内识别局部修改。两次改成相同的词才会记住。\n不保存整句、按键或录像。", 12, .regular, .secondaryLabelColor)
    privacy.maximumNumberOfLines = 2
    privacy.lineBreakMode = .byWordWrapping
    body.put(privacy, 23, 460, 432, 42)
    protect.target = self
    protect.action = #selector(toggleProtection)
    body.put(protect, 22, 509, 426, 23)
    let protection = Look.label(
      "选中短词再打拼音时，临时读取所选文字（最多 16 字）。\n退格删完拼音时保留原词。不保存选区，不用于学习。", 12, .regular, .secondaryLabelColor)
    protection.maximumNumberOfLines = 2
    protection.lineBreakMode = .byWordWrapping
    body.put(protection, 23, 536, 432, 42)
    panel.initialFirstResponder = record
    hub.learning.changed = { [weak self] in
      if let self, self.panel.isVisible { self.refresh() }
    }
    refresh()
  }
  private func button(
    _ b: NSButton, _ title: String, _ action: Selector, _ x: CGFloat, _ y: CGFloat, _ width: CGFloat
  ) {
    b.title = title
    b.bezelStyle = .rounded
    b.action = action
    b.target = self
    body.put(b, x, y, width, 33)
  }
  func show() {
    refresh()
    Look.center(panel)
    NSApp.activate(ignoringOtherApps: true)
    panel.makeKeyAndOrderFront(nil)
    panel.makeFirstResponder(record)
  }
  func windowDidResignKey(_ notification: Notification) { finishCapture() }
  func windowWillClose(_ notification: Notification) {
    finishCapture()
    word.stringValue = ""
  }
  private func refresh() {
    finishCapture()
    protect.state = hub.protectSelection ? .on : .off
    learn.state = hub.learning.enabled ? .on : .off
    let n = hub.words.terms.count
    count.textColor = .secondaryLabelColor
    count.stringValue = n < 100 ? "\(n) / 100" : "词库已满 · 100 / 100"
    empty.isHidden = n > 0
    add.isEnabled = canAdd
    table.reloadData()
  }
  private func finishCapture() {
    capturing = false
    modifierTap.reset()
    record.title = hub.shortcut.label
    note.stringValue = "点击快捷键即可修改，仅在选用 SilentInput 时生效。"
    note.textColor = .secondaryLabelColor
  }
  @objc private func captureKey() {
    if capturing {
      finishCapture()
      return
    }
    panel.makeFirstResponder(record)
    capturing = true
    record.title = "按下新快捷键…"
    note.stringValue = "轻按右 Option，或按 ⌃ / ⌥ 组合键或 F 键。Esc 取消。"
  }
  private func receive(_ e: NSEvent) -> Bool {
    guard capturing else { return false }
    if modifierTap.receive(e, shortcut: .standard) {
      apply(.standard)
      return true
    }
    if e.type == .flagsChanged { return false }
    if e.keyCode == 53 {
      finishCapture()
      return true
    }
    if e.isARepeat { return true }
    guard let chosen = Shortcut(code: e.keyCode, flags: e.modifierFlags) else {
      note.stringValue = "试试轻按右 Option，也可以使用组合键。按 Esc 取消。"
      note.textColor = .systemOrange
      return true
    }
    apply(chosen)
    return true
  }
  private func apply(_ shortcut: Shortcut) {
    hub.shortcut = shortcut
    shortcut.store(in: defaults)
    finishCapture()
    hub.refresh?()
  }
  @objc private func reset() { apply(.standard) }
  @objc private func toggleProtection() {
    hub.protectSelection = protect.state == .on
    defaults.set(hub.protectSelection, forKey: Hub.selectionPreference)
  }
  @objc private func toggleLearning() {
    hub.learning.enabled = learn.state == .on
    defaults.set(hub.learning.enabled, forKey: EditLearning.preference)
  }
  func controlTextDidBeginEditing(_ obj: Notification) { finishCapture() }
  func controlTextDidChange(_ obj: Notification) {
    add.isEnabled = canAdd
  }
  private var canAdd: Bool {
    WordBook.accepts(word.stringValue)
      && hub.words.terms.count < 100 && !hub.words.terms.contains(word.stringValue)
  }
  @objc private func addWord() {
    guard canAdd else { return }
    do {
      try hub.words.remember(word.stringValue)
      word.stringValue = ""
      refresh()
      table.scrollRowToVisible(0)
    } catch { reportError() }
  }
  @objc private func removeWord(_ b: NSButton) {
    let row = table.row(for: b)
    guard hub.words.terms.indices.contains(row) else { return }
    do {
      try hub.words.remove(hub.words.terms[row])
      hub.learning.reset()
      refresh()
    } catch { reportError() }
  }
  private func reportError() {
    count.stringValue = "未能保存，请重试"
    count.textColor = .systemRed
  }
  func numberOfRows(in tableView: NSTableView) -> Int { hub.words.terms.count }
  func tableView(_ tableView: NSTableView, shouldSelectRow row: Int) -> Bool { false }
  func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView?
  {
    guard hub.words.terms.indices.contains(row) else { return nil }
    let v = NSView(frame: NSRect(x: 0, y: 0, width: 412, height: 28))
    let item = Look.label(hub.words.terms[row], 14, .regular)
    v.put(item, 10, 4, 343, 20)
    let remove = NSButton(
      image: NSImage(systemSymbolName: "minus.circle", accessibilityDescription: "移除")!,
      target: self, action: #selector(removeWord(_:)))
    remove.isBordered = false
    remove.contentTintColor = .secondaryLabelColor
    remove.autoresizingMask = [.minXMargin]
    v.put(remove, 380, 4, 22, 21)
    return v
  }

  #if VERIFICATION
    func testKey(_ code: UInt16, flags: NSEvent.ModifierFlags) {
      if !capturing { captureKey() }
      let event = NSEvent.keyEvent(
        with: .keyDown, location: .zero, modifierFlags: flags,
        timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: 0, context: nil,
        characters: "", charactersIgnoringModifiers: "", isARepeat: false, keyCode: code)!
      check(receive(event))
    }
    func testRightOption() {
      captureKey()
      let start = ProcessInfo.processInfo.systemUptime
      for pressed in [true, false] {
        let event = NSEvent.keyEvent(
          with: .flagsChanged, location: .zero, modifierFlags: pressed ? .option : [],
          timestamp: start + (pressed ? 0 : 0.09), windowNumber: 0, context: nil, characters: "",
          charactersIgnoringModifiers: "", isARepeat: false, keyCode: 61)!
        check(receive(event) == !pressed)
      }
    }
    func testAdd(_ term: String) {
      word.stringValue = term
      addWord()
    }
    func testReset() { reset() }
    func testProtection(_ value: Bool) {
      protect.state = value ? .on : .off
      toggleProtection()
    }
    func testLearning(_ value: Bool) {
      learn.state = value ? .on : .off
      toggleLearning()
    }
  #endif
}
