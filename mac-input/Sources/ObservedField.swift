import AppKit
import ApplicationServices
import Carbon

/// The optional observer is bound to the one verified destination, never to a keyboard.
/// Do not ask for Accessibility permission. An untrusted process uses IMK on reactivation.
final class ObservedField: FieldObservation {
  private let origin: Anchor
  private let limit: Int
  private let app: AXUIElement
  private let element: AXUIElement
  private var observer: AXObserver?
  private var handler: ((EditSignal) -> Void)?
  private static weak var active: ObservedField?

  private static func accessible(_ origin: Anchor) -> Bool {
    guard !IsSecureEventInputEnabled(), AXIsProcessTrusted(),
      let front = NSWorkspace.shared.frontmostApplication,
      front.processIdentifier == origin.pid, front.bundleIdentifier == origin.app,
      front.processIdentifier != ProcessInfo.processInfo.processIdentifier
    else { return false }
    return true
  }

  private static func attribute(_ name: String, of item: AXUIElement) -> CFTypeRef? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(item, name as CFString, &value) == .success
    else { return nil }
    return value
  }

  private static func editor(_ app: AXUIElement, for origin: Anchor) -> AXUIElement? {
    guard accessible(origin),
      let focused = attribute(kAXFocusedUIElementAttribute, of: app),
      CFGetTypeID(focused) == AXUIElementGetTypeID()
    else { return nil }
    let result = focused as! AXUIElement
    var pid: pid_t = 0
    guard AXUIElementGetPid(result, &pid) == .success, pid == origin.pid else { return nil }
    return result
  }

  init?(_ window: EditWindow) {
    let anchor = window.origin
    guard Self.active == nil, Self.accessible(anchor) else { return nil }
    let application = AXUIElementCreateApplication(anchor.pid)
    guard AXUIElementSetMessagingTimeout(application, 0.08) == .success,
      let target = Self.editor(application, for: anchor),
      AXUIElementSetMessagingTimeout(target, 0.08) == .success
    else { return nil }
    origin = anchor
    limit = window.original.utf16.count
    app = application
    element = target
  }

  private func matches(_ anchor: Anchor) -> Bool {
    guard anchor == origin, let target = Self.editor(app, for: anchor),
      CFEqual(target, element),
      let role = Self.attribute(kAXRoleAttribute, of: element) as? String,
      role == kAXTextAreaRole || role == kAXTextFieldRole,
      Self.attribute(kAXFocusedAttribute, of: element) as? Bool == true
    else { return false }
    var subrole: CFTypeRef?
    let code = AXUIElementCopyAttributeValue(element, kAXSubroleAttribute as CFString, &subrole)
    if code == .attributeUnsupported || code == .noValue { return role == kAXTextAreaRole }
    guard code == .success, let name = subrole as? String else { return false }
    return name != kAXSecureTextFieldSubrole
  }

  func selection(for anchor: Anchor) -> NSRange? {
    guard matches(anchor),
      let raw = Self.attribute(kAXSelectedTextRangeAttribute, of: element),
      CFGetTypeID(raw) == AXValueGetTypeID()
    else { return nil }
    var value = CFRange()
    guard AXValueGetValue(raw as! AXValue, .cfRange, &value),
      value.location >= 0, value.location != NSNotFound, value.length >= 0
    else { return nil }
    return NSRange(location: value.location, length: value.length)
  }
  func documentLength(for anchor: Anchor) -> Int? {
    guard matches(anchor),
      let n = Self.attribute(kAXNumberOfCharactersAttribute, of: element) as? Int,
      n >= 0, n != NSNotFound
    else { return nil }
    return n
  }
  func read(_ range: NSRange, for anchor: Anchor) -> String? {
    guard range.location == origin.location, range.length > 0, range.length <= limit,
      matches(anchor)
    else { return nil }
    var span = CFRange(location: range.location, length: range.length)
    var value: CFTypeRef?
    guard let requested = AXValueCreate(.cfRange, &span),
      AXUIElementCopyParameterizedAttributeValue(
        element, kAXStringForRangeParameterizedAttribute as CFString, requested, &value)
        == .success,
      let text = value as? String, text.utf16.count == range.length, matches(anchor)
    else { return nil }
    return text
  }

  func start(_ changed: @escaping (EditSignal) -> Void) -> Bool {
    guard Self.active == nil, matches(origin), Thread.isMainThread else { return false }
    var ref: AXObserver?
    let code = AXObserverCreate(
      origin.pid,
      { source, sender, name, _ in
        guard let field = ObservedField.active, let consumer = field.observer,
          CFEqual(consumer, source)
        else { return }
        let event = name as String
        guard CFEqual(sender, field.element),
          event == kAXSelectedTextChangedNotification || event == kAXValueChangedNotification
        else {
          field.handler?(.lost)
          return
        }
        field.handler?(event == kAXSelectedTextChangedNotification ? .selection : .content)
      }, &ref)
    guard code == .success, let ref else { return false }
    for note in [kAXSelectedTextChangedNotification, kAXValueChangedNotification] {
      guard AXObserverAddNotification(ref, element, note as CFString, nil) == .success else {
        return false
      }
    }
    // A focus change is a cancellation signal only. Never inspect the new element.
    _ = AXObserverAddNotification(ref, app, kAXFocusedUIElementChangedNotification as CFString, nil)
    _ = AXObserverAddNotification(ref, element, kAXUIElementDestroyedNotification as CFString, nil)
    observer = ref
    handler = changed
    Self.active = self
    CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(ref), .commonModes)
    return true
  }

  func stop() {
    handler = nil
    if Self.active === self { Self.active = nil }
    if let observer {
      CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .commonModes)
    }
    observer = nil
  }
  deinit { stop() }
}
