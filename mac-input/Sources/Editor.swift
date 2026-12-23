import AppKit
import Carbon

/// Modal editor for the macOS Services path. It owns only an initially empty, private buffer.
final class EditingPanel: NSPanel {
  var command: ((NSEvent) -> Bool)?
  override var canBecomeKey: Bool { true }
  override func sendEvent(_ event: NSEvent) {
    if event.type == .keyDown, command?(event) == true { return }
    super.sendEvent(event)
  }
}

final class Editor: NSObject, NSWindowDelegate, NSTextViewDelegate, InputOwner {
  let hub: Hub
  let panel: EditingPanel
  private let status = Look.label("", 13, .semibold, Look.mint)
  private let heading = Look.label("本次输入", 13, .medium)
  private let message = Look.label("", 12, .regular, .secondaryLabelColor)
  private let text = NSTextView()
  private let record = NSButton()
  private let previous = NSButton()
  private let next = NSButton()
  private let more = NSButton()
  private let letter = NSButton()
  private let split = NSButton()
  private let confirm = NSButton()
  private let remember = NSButton(checkboxWithTitle: "", target: nil, action: nil)
  private var choices: [NSButton] = []
  private var lastChange: Change?
  private var lastWord: String?
  private var expiry: Timer?
  private var dismissed = false
  private let history = UndoManager()
  private let returnsText: Bool
  private(set) var result: String?
  private(set) var learned: String?

  init(hub: Hub, returnsText: Bool) {
    self.hub = hub
    self.returnsText = returnsText
    panel = EditingPanel(
      contentRect: NSRect(x: 0, y: 0, width: 576, height: 472),
      styleMask: [.closable, .titled], backing: .buffered, defer: false)
    super.init()
    panel.title = returnsText ? "SilentInput  ·  无声输入" : "SilentInput  ·  本机试写"
    panel.isReleasedWhenClosed = false
    panel.isRestorable = false
    panel.hidesOnDeactivate = false
    panel.delegate = self
    panel.command = { [weak self] event in self?.shortcut(event) ?? false }
    let body = Canvas(frame: panel.contentView!.bounds)
    panel.contentView = body

    func button(
      _ control: NSButton, _ title: String, _ action: Selector, _ x: CGFloat, _ y: CGFloat,
      _ width: CGFloat
    ) {
      control.title = title
      control.target = self
      control.action = action
      control.bezelStyle = .rounded
      body.put(control, x, y, width, 32)
    }
    body.put(status, 22, 22, 298, 22)
    button(split, "分句  ⇧⌃↩", #selector(segment), 314, 16, 102)
    button(record, "开始  ⌃↩", #selector(toggle), 419, 16, 138)
    let scroll = NSScrollView()
    scroll.borderType = .bezelBorder
    scroll.hasVerticalScroller = true
    body.put(scroll, 24, 63, 528, 104)
    text.isRichText = false
    text.isAutomaticTextReplacementEnabled = false
    text.isAutomaticTextCompletionEnabled = false
    text.isContinuousSpellCheckingEnabled = false
    text.isAutomaticSpellingCorrectionEnabled = false
    text.isAutomaticQuoteSubstitutionEnabled = false
    text.isAutomaticLinkDetectionEnabled = false
    text.isAutomaticDataDetectionEnabled = false
    text.isGrammarCheckingEnabled = false
    text.isAutomaticDashSubstitutionEnabled = false
    text.usesFindPanel = false
    text.usesFontPanel = false
    text.allowsUndo = true
    text.font = .systemFont(ofSize: 18)
    text.textContainerInset = NSSize(width: 9, height: 9)
    text.minSize = NSSize(width: 0, height: scroll.contentSize.height)
    text.maxSize = NSSize(
      width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
    text.isVerticallyResizable = true
    text.isHorizontallyResizable = false
    text.autoresizingMask = [.width]
    text.textContainer?.containerSize = NSSize(
      width: scroll.contentSize.width, height: CGFloat.greatestFiniteMagnitude)
    text.textContainer?.widthTracksTextView = true
    text.delegate = self
    scroll.documentView = text
    body.put(heading, 22, 183, 112, 22)
    button(letter, "单字补选 ▾", #selector(showLetters), 134, 176, 128)
    button(more, "全部整句 ▾", #selector(showMore), 264, 176, 184)
    button(previous, "‹", #selector(prevPiece), 453, 176, 48)
    button(next, "›", #selector(nextPiece), 504, 176, 48)
    for i in 0...4 {
      let b = NSButton(title: "", target: self, action: #selector(pick(_:)))
      b.tag = i
      b.isBordered = false
      b.alignment = .left
      b.setButtonType(.momentaryChange)
      b.lineBreakMode = .byTruncatingTail
      body.put(b, 24, 212 + CGFloat(i * 30), 528, 29)
      choices.append(b)
    }
    body.put(remember, 24, 342, 528, 25)
    body.put(message, 22, 375, 535, 23)
    button(NSButton(), "取消  Esc", #selector(cancel), 301, 419, 107)
    button(confirm, returnsText ? "写入  ⌘↩" : "完成  ⌘↩", #selector(submit), 412, 419, 145)
    confirm.bezelColor = Look.mint
    idle("准备就绪，开始后再无声说话")
  }

  func run() {
    #if VERIFICATION
      panel.alphaValue = 0
      panel.ignoresMouseEvents = true
    #else
      Look.center(panel)
      NSApp.activate(ignoringOtherApps: true)
    #endif
    // Keep a margin below the service registration timeout. No late delivery after dismissal.
    if returnsText {
      let timer = Timer(timeInterval: 105, repeats: false) { [weak self] _ in self?.cancel() }
      expiry = timer
      RunLoop.main.add(timer, forMode: .modalPanel)
    }
    panel.makeKeyAndOrderFront(nil)
    NSApp.runModal(for: panel)
    expiry?.invalidate()
    hub.cancel(self)
    panel.orderOut(nil)
    text.string = ""
    history.removeAllActions()
    lastChange = nil
    lastWord = nil
    for choice in choices {
      choice.title = ""
      choice.toolTip = nil
    }
    remember.title = ""
  }

  func undoManager(for view: NSTextView) -> UndoManager? { history }

  private func shortcut(_ e: NSEvent) -> Bool {
    let flags = e.modifierFlags.intersection([.control, .shift, .command, .option])
    if text.hasMarkedText() { return false }
    if e.keyCode == 53 && flags.isEmpty {
      cancel()
      return true
    }
    guard e.keyCode == 36 || e.keyCode == 76 else { return false }
    if flags == [.command] {
      if !e.isARepeat { submit() }
      return true
    }
    if flags == [.control, .shift] {
      if !e.isARepeat { segment() }
      return true
    }
    if flags == [.control] {
      if !e.isARepeat { toggle() }
      return true
    }
    return false
  }

  @objc func toggle() {
    guard !dismissed, !IsSecureEventInputEnabled() else {
      cancel()
      return
    }
    if !hub.owns(self) {
      if !hub.begin(self) { status.stringValue = hub.status }
    } else if hub.state.phase == .recording {
      hub.stop(self)
    }
  }
  @objc func segment() { hub.split(self) }
  private var unedited: Draft? {
    guard !dismissed, !text.hasMarkedText(), hub.owns(self), let draft = hub.state.draft,
      text.string.utf16.elementsEqual(draft.text.utf16)
    else { return nil }
    return draft
  }
  @objc private func nextPiece() {
    guard unedited != nil && text.selectedRange().length == 0 else { return }
    hub.move(1, by: self)
  }
  @objc private func prevPiece() {
    guard unedited != nil && text.selectedRange().length == 0 else { return }
    hub.move(-1, by: self)
  }
  @objc private func pick(_ button: NSButton) {
    guard !button.isHidden, button.isEnabled, let draft = unedited else { return }
    let selection = text.selectedRange()
    if selection.length > 0 {
      let options = draft.alternatives(selection)
      if options.indices.contains(button.tag) { apply(options[button.tag], selection) }
    } else {
      hub.choose(button.tag, by: self)
    }
  }

  private func apply(_ option: Alternative, _ selection: NSRange) {
    guard let draft = unedited, text.selectedRange() == selection,
      draft.alternatives(selection).contains(option)
    else { return }
    hub.choose(option, by: self)
    if let replacement = option.replacement, unedited != nil {
      let cursor = NSRange(location: selection.location + replacement.utf16.count, length: 0)
      text.setSelectedRange(cursor)
      text.scrollRangeToVisible(cursor)
    }
  }

  private func title(_ option: Alternative) -> String {
    let source = option.index == 3 ? "复核建议  " : ""
    let star = hub.words.matched(option.sentence) != nil ? "★ " : ""
    guard let replacement = option.replacement else { return source + star + option.sentence }
    let edit = replacement.isEmpty ? "删除选中处" : "「\(replacement)」"
    return source + star + edit + "    " + option.sentence
  }

  private struct MenuChoice {
    let value: Alternative
    let range: NSRange
    let request: String
  }
  @objc private func showMore() {
    guard let draft = unedited, let request = hub.state.id else { return }
    let selection = text.selectedRange()
    let menu = NSMenu()
    for option in draft.alternatives(selection) {
      let item = NSMenuItem(
        title: title(option), action: #selector(chooseItem(_:)), keyEquivalent: "")
      item.representedObject = MenuChoice(value: option, range: selection, request: request)
      item.target = self
      if draft.indices[option.part] == option.index { item.state = .on }
      menu.addItem(item)
    }
    guard menu.numberOfItems > 0 else { return }
    menu.popUp(positioning: nil, at: NSPoint(x: 0, y: more.bounds.height), in: more)
  }
  @objc private func chooseItem(_ item: NSMenuItem) {
    guard let choice = item.representedObject as? MenuChoice, choice.request == hub.state.id else {
      return
    }
    apply(choice.value, choice.range)
  }

  private struct LetterChoice {
    let value: MouthLetter
    let range: NSRange
    let request: String
  }
  @objc private func showLetters() {
    guard !IsSecureEventInputEnabled(), let draft = unedited, let request = hub.state.id else {
      return
    }
    let selection = text.selectedRange()
    let menu = NSMenu()
    for option in draft.lettersFor(selection) {
      let item = NSMenuItem(
        title: "换成「\(option.value)」", action: #selector(chooseLetter(_:)), keyEquivalent: "")
      item.representedObject = LetterChoice(value: option, range: selection, request: request)
      item.target = self
      menu.addItem(item)
    }
    guard menu.numberOfItems > 0 else { return }
    menu.popUp(positioning: nil, at: NSPoint(x: 0, y: letter.bounds.height), in: letter)
  }
  @objc private func chooseLetter(_ item: NSMenuItem) {
    guard !IsSecureEventInputEnabled(), let draft = unedited,
      let choice = item.representedObject as? LetterChoice, choice.request == hub.state.id,
      text.selectedRange() == choice.range, draft.lettersFor(choice.range).contains(choice.value)
    else { return }
    // A normal undoable edit in our own text view. No change to the engine or client document.
    text.breakUndoCoalescing()
    text.insertText(choice.value.value, replacementRange: choice.range)
    text.breakUndoCoalescing()
    refreshChange()
  }

  func windowShouldClose(_ sender: NSWindow) -> Bool {
    cancel()
    return false
  }
  @objc func cancel() {
    guard !dismissed else { return }
    dismissed = true
    hub.cancel(self)
    if NSApp.modalWindow === panel { NSApp.stopModal() }
  }

  @objc func submit() {
    guard !dismissed, !text.hasMarkedText(), !IsSecureEventInputEnabled(),
      hub.owns(self), hub.state.phase == .reviewing,
      Self.allowed(text.string), let draft = hub.take(self)
    else { return }
    result = text.string
    if remember.state == .on, let edit = Change.between(draft.text, text.string),
      edit == lastChange,
      let word = Change.word(draft.text, text.string, selection: text.selectedRange()),
      word == lastWord
    {
      learned = word
    }
    cancel()
  }

  static func allowed(_ value: String) -> Bool {
    value.utf16.count <= 2048 && !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
  }
  func textDidChange(_ notification: Notification) { refreshChange() }
  func textViewDidChangeSelection(_ notification: Notification) { refreshChange() }

  private func refreshChange() {
    guard hub.owns(self), let draft = hub.state.draft else { return }
    let edited = unedited == nil
    let selection = text.selectedRange()
    let looking = !edited && selection.length > 0
    let change = text.hasMarkedText() ? nil : Change.between(draft.text, text.string)
    let word = Change.word(draft.text, text.string, selection: text.selectedRange())
    if lastChange != change || word != lastWord { remember.state = .off }
    lastChange = change
    lastWord = word
    remember.isHidden = change == nil || word == nil
    if let change, let word {
      let detail = change.old.isEmpty ? "新增「\(change.new)」" : "「\(change.old)」改为「\(change.new)」"
      remember.title = "\(detail)    记住「\(word)」到本机词库"
    }
    confirm.isEnabled = Self.allowed(text.string) && !text.hasMarkedText()
    previous.isEnabled = !edited && !looking && draft.position > 0
    next.isEnabled = !edited && !looking && draft.position + 1 < draft.pieces.count
    let options = looking ? draft.alternatives(selection) : []
    more.isHidden = false
    letter.isHidden = !looking || draft.lettersFor(selection).isEmpty
    if looking {
      heading.stringValue = options.isEmpty && letter.isHidden ? "没有匹配的整句" : "只改选中处"
      more.title = "整句改法  \(options.count)  ▾"
      more.isEnabled = !options.isEmpty
      message.stringValue =
        options.isEmpty ? "试试扩大或缩小选区，也可直接打字修改。每次选同一句内的 1–8 个汉字。" : "每一项均为完整候选，选区外原文不变。取消选区可查看全部整句。"
      if !letter.isHidden {
        message.stringValue = "单字补选只核对口型，字义请自己确认。选后可按 ⌘Z 撤销。"
      }
    } else {
      heading.stringValue = edited ? "键盘校对中" : "第 \(draft.position+1) / \(draft.pieces.count) 句"
      more.title = "全部整句  \(draft.active.slots.count)  ▾"
      more.isEnabled = !edited && draft.active.slots.count > 1
      message.stringValue =
        edited ? "可选中含改字的完整词语再勾选。撤销到原句可重新选择候选。" : "选中 1–8 个字查看改法，或直接打字。★ 表示个人词库。默认不记忆。"
    }
    var row = 0
    for (i, b) in choices.enumerated() {
      if i == 4 && (looking || edited) {
        b.isHidden = true
        b.isEnabled = false
        continue
      }
      let value =
        looking
        ? (options.indices.contains(i) ? title(options[i]) : nil)
        : Look.candidate(draft, i, hub.words)
      b.isHidden = value == nil
      b.isEnabled = !edited
      guard let value else { continue }
      b.setFrameOrigin(NSPoint(x: 24, y: 212 + CGFloat(row * 30)))
      row += 1
      let on = !looking && draft.itemIndex(i) == draft.indices[draft.position]
      b.title = (on ? "✓   " : "     ") + value
      b.font = .systemFont(ofSize: 15, weight: on ? .semibold : .regular)
      b.contentTintColor = on || i == 4 ? Look.mint : .labelColor
      b.toolTip = value
    }
  }

  private func idle(_ label: String) {
    status.stringValue = label
    remember.isHidden = true
    confirm.isEnabled = false
    split.isEnabled = false
    record.isEnabled = true
    record.title = "开始  ⌃↩"
    next.isEnabled = false
    previous.isEnabled = false
    more.isHidden = true
    letter.isHidden = true
    for choice in choices { choice.isHidden = true }
    heading.stringValue = "本句候选"
    text.isEditable = false
    text.isSelectable = false
    text.string = ""
    message.stringValue = returnsText ? "确认后返回调用方。取消或超时不返回文字。" : "试写仅在本窗口有效。需要保留时可自行选中文字复制。"
  }

  func didChange(_ state: Session) {
    guard !dismissed else { return }
    switch state.phase {
    case .waiting:
      idle("正在等待手机确认…")
      record.isEnabled = false
    case .recording:
      status.stringValue = "●  输入中，再按 ⌃↩ 结束"
      record.title = "结束  ⌃↩"
      record.isEnabled = true
      split.isEnabled = true
    case .decoding:
      status.stringValue = "正在识别与复核口型…"
      split.isEnabled = false
      record.isEnabled = false
    case .reviewing:
      guard let draft = state.draft else { return }
      status.stringValue = "请校对后确认"
      record.title = "已结束"
      record.isEnabled = false
      split.isEnabled = false
      text.isEditable = true
      text.isSelectable = true
      if text.string != draft.text {
        text.string = draft.text
        history.removeAllActions()
        panel.makeFirstResponder(text)
        text.setSelectedRange(NSRange(location: text.string.utf16.count, length: 0))
      }
      refreshChange()
    case .idle: break
    }
  }

  func interrupted(_ message: String) {
    if hub.link == .disconnected || hub.link == .failed { cancel() } else { idle(message) }
  }

  #if VERIFICATION
    func selectForTest(_ range: NSRange) -> [Alternative] {
      text.setSelectedRange(range)
      refreshChange()
      return unedited?.alternatives(range) ?? []
    }
    func verifyOption(_ option: Alternative, range: NSRange, request: String) {
      let item = NSMenuItem()
      item.representedObject = MenuChoice(value: option, range: range, request: request)
      chooseItem(item)
    }
    var hasLetterMenu: Bool { !letter.isHidden }
    func verifyLetter(_ option: MouthLetter, range: NSRange, request: String) {
      let item = NSMenuItem()
      item.representedObject = LetterChoice(value: option, range: range, request: request)
      chooseLetter(item)
    }
    func undoForTest() { history.undo() }
    func checkRow(_ row: Int) { pick(choices[row]) }
    func markForTest(_ marked: String, replacing: NSRange) -> Bool {
      text.setMarkedText(
        marked, selectedRange: NSRange(location: marked.utf16.count, length: 0),
        replacementRange: replacing)
      return text.hasMarkedText() && !confirm.isEnabled && remember.isHidden
    }
    func completeForTest(_ replacement: String) -> Bool {
      let range = text.markedRange()
      guard range.location != NSNotFound else { return false }
      text.insertText(replacement, replacementRange: range)
      return !text.hasMarkedText() && confirm.isEnabled && !remember.isHidden
        && remember.state == .off
    }
    var visibleRows: [String] { choices.filter { !$0.isHidden && $0.isEnabled }.map(\.title) }
    func optInForTest() {
      guard !remember.isHidden else { return }
      remember.state = .on
    }
    func checkEdit(_ value: String, save: Bool) {
      text.string = value
      refreshChange()
      if save && !remember.isHidden { remember.state = .on }
    }
    var content: String { text.string }
  #endif
}
