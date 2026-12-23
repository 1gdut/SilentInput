import AppKit
import Carbon
import CoreGraphics

/// Some text clients do not forward every flagsChanged event to IMK.
/// Sample just the modifier state while this source is selected. No event tap,
/// accessibility permission, input monitoring permission or user text involved.
struct OptionPulse {
  enum Side { case up, right, other }
  struct Contact: Equatable {
    let pid: pid_t
    let keys: UInt32
    let clicks: UInt32
  }
  private var ready = false
  private(set) var held = false
  private var down: TimeInterval = 0
  private var start: Contact?
  private var handledThrough: TimeInterval?

  static func clicks() -> UInt32 {
    func count(_ type: CGEventType) -> UInt32 {
      CGEventSource.counterForEventType(.combinedSessionState, eventType: type)
    }
    return count(.leftMouseDown) &+ count(.rightMouseDown) &+ count(.otherMouseDown)
  }

  static func side(_ flags: CGEventFlags, rightKey: @autoclosure () -> Bool) -> Side {
    // NX_DEVICELALTKEYMASK / NX_DEVICERALTKEYMASK, IOLLEvent.h. Some
    // keyboards expose only the generic Option bit. Query only key 61 there.
    let alternate = flags.contains(.maskAlternate)
    let right = flags.rawValue & 0x40 != 0
    let left = flags.rawValue & 0x20 != 0
    if !flags.intersection([.maskShift, .maskCommand, .maskControl, .maskSecondaryFn]).isEmpty {
      return .other
    }
    guard alternate else { return right || left ? .other : .up }
    if left { return .other }
    return right || rightKey() ? .right : .other
  }

  // Reuse the same two-edge filter for a lone left or right Shift. Reject
  // Shift combined with any other modifier, including both Shift keys.
  static func shiftSide(_ flags: CGEventFlags) -> Side {
    guard
      flags.intersection([.maskAlternate, .maskControl, .maskCommand, .maskSecondaryFn]).isEmpty,
      flags.rawValue & 0x6 != 0x6
    else { return .other }
    return flags.contains(.maskShift) ? .right : .up
  }

  mutating func interrupt() {
    ready = false
    start = nil
  }

  // An ordinary key with this modifier up cannot be part of its next tap.
  // Preserve readiness even if the next press comes before the timer fires.
  mutating func keyDown(modified: Bool) {
    if held || modified { interrupt() }
  }

  /// An IMK delivery is authoritative for taps shorter than the sample interval.
  /// Once Quartz has seen the press, only that path may release it, even when
  /// the host also forwards both events or the IMK callback arrives late.
  mutating func acceptForwarded(time: TimeInterval) -> Bool {
    guard !held, time.isFinite, handledThrough.map({ time > $0 }) ?? true else { return false }
    handledThrough = time
    return true
  }

  mutating func sample(
    _ side: Side, time: TimeInterval, contact: @autoclosure () -> Contact?
  ) -> Bool {
    switch side {
    case .other:
      interrupt()
      return false
    case .right:
      guard !held else { return false }
      held = true
      down = time
      start = ready ? contact() : nil
      ready = false
      return false
    case .up:
      ready = true
      guard held else { return false }
      held = false
      handledThrough = time
      defer { start = nil }
      guard let start, time >= down, time - down <= 0.75, start == contact() else { return false }
      return true
    }
  }
}

/// The IMK fallback for a tap shorter than a sample. Any other key or
/// change of foreground app invalidates it, including shortcuts the host ate.
struct ShiftTap {
  private var press: (UInt16, TimeInterval, OptionPulse.Contact)?
  mutating func cancel() { press = nil }
  mutating func flags(
    _ code: UInt16, _ flags: CGEventFlags, _ time: TimeInterval,
    contact: @autoclosure () -> OptionPulse.Contact?
  ) -> Bool {
    let before = press
    press = nil
    guard code == 56 || code == 60, let here = contact() else { return false }
    switch OptionPulse.shiftSide(flags) {
    case .right:
      if before == nil { press = (code, time, here) }
      return false
    case .up:
      guard let (key, down, start) = before else { return false }
      return key == code && time >= down && time - down <= 0.75 && start == here
    case .other: return false
    }
  }
}

/// A flags-only tap can arrive just before IMK activates the editor.
/// Never replay it after another input, app change or delayed main loop.
struct PendingTap {
  enum Step: Equatable { case wait, retry, last, cancel }
  let contact: OptionPulse.Contact
  let born: TimeInterval
  private var attempt = 0
  init(_ contact: OptionPulse.Contact, at time: TimeInterval) {
    self.contact = contact
    born = time
  }
  mutating func advance(_ current: OptionPulse.Contact?, at now: TimeInterval) -> Step {
    let age = now - born
    guard current == contact, age >= 0, age <= 0.25 else { return .cancel }
    if age >= 0.15 { return .last }
    if attempt == 0 && age >= 0.02 || attempt == 1 && age >= 0.07 {
      attempt += 1
      return .retry
    }
    return .wait
  }
}

/// One owner per input source. A press cannot migrate to another client.
final class RightOption {
  private weak var client: SilentInputController?
  private weak var hub: Hub?
  private var selectionObserver: NSObjectProtocol?
  private var timer: DispatchSourceTimer?
  private var pulse = OptionPulse()
  private var shift = OptionPulse()
  private var forwardedShift = ShiftTap()
  private var pending: PendingTap?
  private var hint: Palette?

  private static var selected: Bool {
    guard let id = Bundle.main.bundleIdentifier,
      let source = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
      let p = TISGetInputSourceProperty(source, kTISPropertyInputSourceID)
    else { return false }
    return (Unmanaged<CFString>.fromOpaque(p).takeUnretainedValue() as String) == id
  }

  func start(_ hub: Hub) {
    self.hub = hub
    let name = Notification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String)
    selectionObserver = DistributedNotificationCenter.default().addObserver(
      forName: name, object: nil, queue: .main
    ) { [weak self] _ in
      self?.update()
    }
    update()
  }

  func bind(_ controller: SilentInputController) {
    // A host may activate IMK on the first modifier press itself. Keep that
    // in-flight contact for the same foreground PID, never across editors.
    if let client, client !== controller { resetPulses() }
    client = controller
    hint?.hide()
    update()
  }

  func unbind(_ controller: SilentInputController) {
    guard client === controller else { return }
    resetPulses()
    client = nil
    hint?.hide()
    update()
  }

  func update() {
    guard hub != nil, Self.selected else {
      clear()
      return
    }
    guard timer == nil else { return }
    #if KEYBOARD_PROBE
      Probe.trace("source selected")
    #endif
    let source = DispatchSource.makeTimerSource(queue: .main)
    source.schedule(deadline: .now(), repeating: .milliseconds(10), leeway: .milliseconds(2))
    source.setEventHandler { [weak self] in self?.tick() }
    timer = source
    source.resume()
  }

  func interrupt(_ controller: SilentInputController, flags: NSEvent.ModifierFlags) {
    if client === controller {
      pending = nil
      pulse.keyDown(modified: flags.contains(.option))
      shift.keyDown(modified: flags.contains(.shift))
      forwardedShift.cancel()
      hint?.hide()
    }
  }

  func shiftEvent(_ controller: SilentInputController, _ event: NSEvent) {
    guard client === controller, event.type == .flagsChanged else { return }
    let flags = CGEventFlags(rawValue: UInt64(event.modifierFlags.rawValue))
    if forwardedShift.flags(event.keyCode, flags, event.timestamp, contact: Self.contact()),
      shift.acceptForwarded(time: event.timestamp)
    {
      switchLanguage()
    }
  }

  func switchLanguage(fromMenu: Bool = false) {
    guard let hub, Application.shared?.editing == false,
      !IsSecureEventInputEnabled(), fromMenu || (Self.selected && client != nil),
      hub.switchKeyboard()
    else { return }
    pending = nil
    client?.cancelPinyin()
    if !fromMenu {
      if hint == nil { hint = Palette() }
      hint?.show(hub.keyboard.label, "", at: client?.rect(), expires: 0.8)
    }
    #if KEYBOARD_PROBE
      Probe.trace(hub.keyboard == .english ? "mode english" : "mode pinyin")
    #endif
  }

  func forwarded(_ controller: SilentInputController, event: NSEvent) {
    guard client === controller, Self.selected, pulse.acceptForwarded(time: event.timestamp) else {
      return
    }
    tap()
  }

  private func tap() {
    guard pending == nil, let contact = Self.contact() else {
      pending = nil
      return
    }
    let request = PendingTap(contact, at: ProcessInfo.processInfo.systemUptime)
    if client?.fromRightOption(waitForSession: true) != true {
      pending = request
    }
  }

  private func resumeTap(_ now: TimeInterval, side: OptionPulse.Side) {
    guard var request = pending else { return }
    pending = nil
    guard side == .up else { return }
    switch request.advance(Self.contact(), at: now) {
    case .cancel: return
    case .wait: pending = request
    case .retry:
      if client?.fromRightOption(waitForSession: true) != true { pending = request }
    case .last:
      if let client {
        _ = client.fromRightOption(waitForSession: false)
      } else {
        if hint == nil { hint = Palette() }
        hint?.show("输入会话未接通", "系统尚未提供输入框", at: nil, expires: 2)
        #if KEYBOARD_PROBE
          Probe.trace("no active client")
        #endif
      }
    }
  }

  private static func contact() -> OptionPulse.Contact? {
    guard selected, !IsSecureEventInputEnabled(), Application.shared?.editing == false,
      let front = NSWorkspace.shared.frontmostApplication,
      front.bundleIdentifier != Bundle.main.bundleIdentifier, NSEvent.pressedMouseButtons == 0
    else { return nil }
    #if KEYBOARD_PROBE
      guard Probe.localClient else { return nil }
    #endif
    // Compare only whether *any* key or mouse button intervened. No key
    // identity, characters, event stream or persistent counter is collected.
    func count(_ type: CGEventType) -> UInt32 {
      CGEventSource.counterForEventType(.combinedSessionState, eventType: type)
    }
    return OptionPulse.Contact(
      pid: front.processIdentifier, keys: count(.keyDown),
      clicks: OptionPulse.clicks())
  }

  private func tick() {
    guard timer != nil else { return }
    let flags = CGEventSource.flagsState(.combinedSessionState)
    let now = ProcessInfo.processInfo.systemUptime
    if shift.sample(OptionPulse.shiftSide(flags), time: now, contact: Self.contact()) {
      switchLanguage()
    }
    guard hub?.shortcut.modifierTap == true else {
      pulse = OptionPulse()
      return
    }
    let side = OptionPulse.side(
      flags, rightKey: CGEventSource.keyState(.combinedSessionState, key: 61))
    resumeTap(now, side: side)
    guard pulse.sample(side, time: now, contact: Self.contact())
    else { return }
    guard Self.selected, hub?.shortcut.modifierTap == true, !IsSecureEventInputEnabled() else {
      return
    }
    #if KEYBOARD_PROBE
      Probe.trace("session tap")
    #endif
    tap()
  }

  private func clear() {
    timer?.cancel()
    hint?.hide()
    timer = nil
    resetPulses()
  }

  private func resetPulses() {
    pending = nil
    pulse = OptionPulse()
    shift = OptionPulse()
    forwardedShift.cancel()
  }

  func stop() {
    clear()
    if let selectionObserver {
      DistributedNotificationCenter.default().removeObserver(selectionObserver)
    }
    selectionObserver = nil
    client = nil
    hub = nil
  }
  deinit { stop() }
}
