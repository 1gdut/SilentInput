import AppKit
import Carbon
import InputMethodKit

/// Only two presses are needed. Never transfer an in-flight result to a new insertion point.
final class InputFlow: InputOwner {
  let hub: Hub
  weak var host: FocusedClient?
  private var start: DictationTarget?
  private var stopped = false
  private var pairingStart: TimeInterval?
  private let now: () -> TimeInterval
  init(
    hub: Hub, host: FocusedClient,
    now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
  ) {
    self.hub = hub
    self.host = host
    self.now = now
  }

  private func validate() -> Location? {
    guard let host, var bound = start else { return nil }
    let destination = host.destination()
    guard start != nil, let here = bound.match(destination) else { return nil }
    start = bound
    return here
  }

  func handle(_ key: Key, repeated: Bool = false, waitForSession: Bool = false) -> Bool {
    let pairing = hub.isPreparing(self)
    let active = hub.owns(self)
    if repeated && key != .passthrough { return key == .record || active || pairing }
    guard key == .record else {
      guard active || pairing else { return false }
      deactivate()
      return key == .escape
    }
    if pairing {
      deactivate()
      return true
    }
    if active {
      guard validate() != nil else {
        deactivate()
        return true
      }
      if !stopped && (hub.state.phase == .waiting || hub.state.phase == .recording) {
        stopped = true
        hub.stop(self)
      }
      return true
    }
    guard let host else { return true }
    let target = host.destination()
    guard case .active(let place) = target else {
      if waitForSession {
        switch target {
        case .unavailable, .composing: return false
        default: break
        }
      }
      let (title, detail) = target.notice
      host.present(title, detail, draft: nil, expires: 2)
      return true
    }
    guard !hub.occupied, hub.link != .busy, !hub.isArmed else {
      host.present("上次输入尚未结束", "请稍后再试", draft: nil, expires: 2)
      return true
    }
    start = DictationTarget(place)
    stopped = false
    if hub.link == .ready {
      if !hub.begin(self, direct: true) { start = nil }
    } else {
      pairingStart = now()
      hub.prepare(self)
      if !hub.isPreparing(self) && !hub.owns(self) {
        start = nil
        pairingStart = nil
      }
    }
    return true
  }

  func paired() {
    defer { pairingStart = nil }
    guard let t = pairingStart, now() >= t, now() - t < 90,
      validate() != nil, hub.begin(self, direct: true)
    else {
      self.start = nil
      return
    }
  }

  func deactivate() {
    start = nil
    stopped = false
    pairingStart = nil
    hub.cancelPreparation(self)
    hub.cancel(self)
    host?.hide()
  }

  func didChange(_ state: Session) {
    guard start != nil, let host else {
      deactivate()
      return
    }
    switch state.phase {
    case .waiting:
      host.present("等待 iPhone", "", draft: nil, expires: nil)
    case .recording:
      host.recording(hub.shortcut)
    case .decoding:
      guard stopped else {
        deactivate()
        return
      }
      host.present("识别中", "", draft: nil, expires: nil)
    case .reviewing:
      guard stopped, let draft = hub.take(self) else {
        deactivate()
        return
      }
      let value = draft.directText(words: hub.words.terms)
      // Revalidate at the last moment. No geometry or document reads are
      // required while waiting, recording or decoding.
      guard !value.isEmpty, let here = validate() else {
        deactivate()
        return
      }
      // Release before calling the client. A write can synchronously end an IMK session.
      start = nil
      stopped = false
      host.hide()
      if host.submit(value, at: here) {
        hub.events.send(.submitted(value, here, host))
      }
    case .idle: break
    }
  }

  func motion(_ level: Int) {
    guard !stopped, hub.owns(self), hub.state.phase == .recording else { return }
    host?.motion(level)
  }

  func interrupted(_ message: String) {
    let same = validate() != nil
    deactivate()
    if same { host?.present(message, "", draft: nil, expires: 2.5) }
  }
}

@objc(SilentInputController)
final class SilentInputController: IMKInputController, FocusedClient, TypingClient {
  private lazy var typing = Typing(self)
  private var current: InputFlow?
  private var isActive = false
  private var modifierTap = ModifierTap()
  private let palette = Palette()

  override func recognizedEvents(_ sender: Any!) -> Int {
    return Int(NSEvent.EventTypeMask([.keyDown, .flagsChanged]).rawValue)
  }

  override func activateServer(_ sender: Any!) {
    super.activateServer(sender)
    isActive = true
    Application.shared?.rightOption.bind(self)
    #if KEYBOARD_PROBE
      if Probe.localClient { Probe.trace("activated") }
    #endif
    Application.shared?.hub.events.send(.appeared(self))
  }
  override func deactivateServer(_ sender: Any!) {
    typing.cancel()
    if isActive { Application.shared?.hub.events.send(.leaving(self)) }
    isActive = false
    Application.shared?.rightOption.unbind(self)
    modifierTap.reset()
    current?.deactivate()
    super.deactivateServer(sender)
  }
  override func inputControllerWillClose() {
    typing.cancel()
    Application.shared?.hub.events.send(.closed(self))
    isActive = false
    Application.shared?.rightOption.unbind(self)
    modifierTap.reset()
    current?.deactivate()
    current = nil
    super.inputControllerWillClose()
  }
  override func commitComposition(_ sender: Any!) {
    // IMK can finish a marked pinyin composition while the same field
    // remains active. Only an actual loss of focus terminates its voice session.
    typing.cancel()
  }
  override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
    #if KEYBOARD_PROBE
      guard Probe.localClient else { return false }
      if event?.type == .keyDown && !isActive { Probe.trace("key before activation") }
    #endif
    guard let event, isActive, let app = Application.shared else { return false }
    let hub = app.hub
    guard !IsSecureEventInputEnabled(), !app.editing else {
      typing.cancel()
      current?.deactivate()
      hub.events.send(.privateField)
      modifierTap.reset()
      return false
    }
    if event.type == .keyDown { app.rightOption.interrupt(self, flags: event.modifierFlags) }
    if event.type == .flagsChanged { app.rightOption.shiftEvent(self, event) }
    #if KEYBOARD_PROBE
      if event.type == .flagsChanged && event.keyCode == 61 {
        Probe.trace(event.modifierFlags.contains(.option) ? "forwarded press" : "forwarded release")
      }
    #endif
    let tapped = modifierTap.receive(event, shortcut: hub.shortcut)
    if tapped {
      app.rightOption.forwarded(self, event: event)
      return true
    }
    guard event.type == .keyDown else { return false }
    let key = Key.value(code: event.keyCode, flags: event.modifierFlags, shortcut: hub.shortcut)
    if key != .record {
      if current?.handle(key) == true { return true }
      if typing.handle(event, hub: hub) { return true }
      #if KEYBOARD_PROBE
        if event.type == .keyDown { Probe.trace("key passed through") }
      #endif
      if key == .passthrough {
        hub.events.send(.selection(self, deleting: event.keyCode == 51 || event.keyCode == 117))
      }
      return false
    }
    return toggle(hub, repeated: event.isARepeat)
  }

  func cancelPinyin() { typing.cancel() }

  func fromRightOption(waitForSession: Bool) -> Bool {
    guard isActive, let app = Application.shared, !app.editing, app.hub.shortcut.modifierTap,
      !IsSecureEventInputEnabled()
    else { return true }
    modifierTap.reset()
    return toggle(app.hub, repeated: false, waitForSession: waitForSession)
  }

  private func toggle(_ hub: Hub, repeated: Bool, waitForSession: Bool = false) -> Bool {
    typing.cancel()
    if current == nil { current = InputFlow(hub: hub, host: self) }
    return current?.handle(.record, repeated: repeated, waitForSession: waitForSession) ?? false
  }

  private func snapshot(ownMark: NSRange?) -> Destination {
    #if KEYBOARD_PROBE
      guard Probe.localClient else { return .unavailable }
    #endif
    guard isActive, !IsSecureEventInputEnabled(), let client = client(),
      let app = client.bundleIdentifier(), !app.isEmpty, app != Bundle.main.bundleIdentifier,
      let front = NSWorkspace.shared.frontmostApplication, front.bundleIdentifier == app
    else { return .unavailable }
    let marked = client.markedRange()
    let here = Location(
      client: client, app: app, pid: front.processIdentifier, selection: client.selectedRange(),
      clicks: OptionPulse.clicks())
    return here.checkingMark(marked, own: ownMark)
  }

  func destination() -> Destination {
    let result = snapshot(ownMark: nil)
    guard case .active(let here) = result else { return result }
    #if KEYBOARD_PROBE
      return Probe.destination(here)
    #else
      return .resolve(here)
    #endif
  }

  func editingLocation(ownMark: NSRange?) -> Location? {
    guard case .active(let here) = snapshot(ownMark: ownMark) else { return nil }
    return here
  }

  // Prefer the standard IMK composition contract across clients. Do not
  // examine application names, executable paths or embedded frameworks.
  func supportsPreedit(_ place: Location) -> Bool {
    guard let client = client(), ObjectIdentifier(client) == ObjectIdentifier(place.client) else {
      return false
    }
    return client.responds(
      to: NSSelectorFromString("setMarkedText:selectionRange:replacementRange:"))
      && client.responds(to: NSSelectorFromString("markedRange"))
  }
  func selectedText(_ range: NSRange) -> String? {
    guard Application.shared?.hub.protectSelection == true, (1...16).contains(range.length),
      let client = client(),
      client.responds(to: NSSelectorFromString("stringFromRange:actualRange:")),
      editingLocation(ownMark: nil)?.selection == range
    else { return nil }
    var actual = NSRange(location: NSNotFound, length: 0)
    let text = client.string(from: range, actualRange: &actual)
    return actual == range ? text : nil
  }
  func finishSelection(_ text: String) {
    client()?.insertText(text, replacementRange: NSRange(location: NSNotFound, length: 0))
  }
  func discardMark() {
    client()?.insertText("", replacementRange: NSRange(location: NSNotFound, length: 0))
  }
  func mark(_ text: String, cursor: Int) -> NSRange? {
    guard isActive, !IsSecureEventInputEnabled(), let client = client() else { return nil }
    client.setMarkedText(
      text, selectionRange: NSRange(location: cursor, length: 0),
      replacementRange: NSRange(location: NSNotFound, length: 0))
    let range = client.markedRange()
    return range.location != NSNotFound && range.length > 0 ? range : nil
  }
  func rect() -> NSRect? {
    guard isActive, !IsSecureEventInputEnabled(), let client = client() else { return nil }
    var line = NSRect.zero
    // IMK index zero denotes the start of the inline session, or the current
    // selection if no marked text exists. It is not a document offset.
    if client.responds(to: NSSelectorFromString("attributesForCharacterIndex:lineHeightRectangle:"))
    {
      _ = client.attributes(forCharacterIndex: 0, lineHeightRectangle: &line)
    }
    return CandidatePlacement.anchor(
      line: line,
      fallback: {
        guard client.responds(to: NSSelectorFromString("firstRectForCharacterRange:actualRange:"))
        else { return nil }
        let selection = client.selectedRange()
        guard selection.location != NSNotFound, selection.location >= 0 else { return nil }
        let start = NSRange(location: selection.location, length: 0)
        return client.firstRect(forCharacterRange: start, actualRange: nil)
      }, screens: Look.panelScreens.map(\.visibleFrame))
  }
  func submit(_ value: String, at place: Location) -> Bool {
    guard isActive, !IsSecureEventInputEnabled(), let client = client(),
      ObjectIdentifier(client) == ObjectIdentifier(place.client),
      NSWorkspace.shared.frontmostApplication?.processIdentifier == place.pid,
      OptionPulse.clicks() == place.clicks
    else { return false }
    if place.detachedMark != nil {
      guard client.selectedRange() == place.selection, place.selection.length == 0 else {
        return false
      }
      #if KEYBOARD_PROBE
        Probe.trace("insert outside marked range")
      #endif
    }
    #if KEYBOARD_PROBE
      guard Probe.localClient else { return false }
      Probe.submitted(value)
    #endif
    client.insertText(value, replacementRange: place.insertionRange)
    return true
  }
  func present(_ title: String, _ detail: String, draft: Draft?, expires: TimeInterval?) {
    #if KEYBOARD_PROBE
      if title == "仍在组字" { Probe.trace("blocked by reported composition") }
    #endif
    palette.show(title, detail, at: rect(), expires: expires)
  }
  func recording(_ shortcut: Shortcut) {
    palette.recording(shortcut, at: rect())
    #if KEYBOARD_PROBE
      DispatchQueue.main.asyncAfter(deadline: .now() + 0.04) { [weak self] in
        if let window = self?.palette.window, window.isVisible, window.isOnActiveSpace,
          window.occlusionState.contains(.visible), Probe.localClient
        {
          Probe.trace("visible capsule")
        }
      }
    #endif
  }
  func motion(_ level: Int) { palette.motion(level) }
  override func menu() -> NSMenu! {
    let menu = NSMenu()
    let mode = menu.addItem(
      withTitle: Application.shared?.hub.keyboard == .pinyin ? "切换到英文直输  ⇧" : "切换到中文拼音  ⇧",
      action: #selector(changeLanguage(_:)), keyEquivalent: "")
    mode.target = self
    let open = menu.addItem(
      withTitle: "SilentInput 设置…", action: #selector(showSettings(_:)), keyEquivalent: "")
    open.target = self
    return menu
  }
  @objc private func changeLanguage(_ sender: Any?) {
    Application.shared?.rightOption.switchLanguage(fromMenu: true)
  }
  @objc private func showSettings(_ sender: Any?) {
    Application.shared?.showPreferences()
  }
  func hide() { palette.hide() }
}
