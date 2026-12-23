import Foundation

/// A snapshot from an active IMK client. Selected text and caret geometry are
/// not needed for ordinary delivery. An unreported range is not an offset of 0.
struct Location {
  let client: AnyObject
  let app: String
  let pid: Int32
  let selection: NSRange
  var clicks: UInt32 = 0
  private(set) var detachedMark: NSRange?

  /// IMK can keep a previous inline range after a view has ended composition
  /// and moved its caret. Never clear that other span or type over it.
  func checkingMark(_ marked: NSRange, own: NSRange?) -> Destination {
    if let own { return marked == own ? .active(self) : .composing }
    if marked.location == NSNotFound || marked.length == 0 { return .active(self) }
    guard selection.length == 0, selection.location >= 0, selection.location < Int.max - 4096,
      marked.location >= 0, marked.length > 0, marked.length < Int.max - marked.location,
      selection.location < marked.location || selection.location > NSMaxRange(marked)
    else { return .composing }
    var here = self
    here.detachedMark = marked
    return .active(here)
  }

  var insertionRange: NSRange {
    detachedMark == nil ? NSRange(location: NSNotFound, length: 0) : selection
  }

  var unknown: Bool {
    selection.location == NSNotFound && (selection.length == 0 || selection.length == NSNotFound)
  }
}

enum Destination {
  case active(Location)
  case unavailable
  case composing
  case selected
  case invalid

  static func resolve(_ place: Location) -> Self {
    let range = place.selection
    guard place.pid > 0, !place.app.isEmpty else { return .unavailable }
    if place.unknown { return .active(place) }
    guard range.location >= 0, range.location < Int.max - 4096, range.length >= 0,
      range.length < Int.max - range.location
    else { return .invalid }
    return range.length == 0 ? .active(place) : .selected
  }

  var notice: (String, String) {
    switch self {
    case .selected: return ("已选中文字", "取消选区后再开始无声输入")
    case .composing: return ("仍在组字", "先完成或取消这次组字")
    case .invalid: return ("选区状态异常", "本次未写入")
    default: return ("输入会话未接通", "请重新激活输入框")
    }
  }
}

/// One short-lived binding. Known caret movement is evidence of a change.
/// Missing offsets never substitute for a validated client, process or focus.
struct DictationTarget {
  private let client: ObjectIdentifier
  private let app: String
  private let pid: Int32
  private let clicks: UInt32
  private var caret: Int?
  private var detachedMark: NSRange?
  init(_ place: Location) {
    client = ObjectIdentifier(place.client)
    app = place.app
    pid = place.pid
    clicks = place.clicks
    detachedMark = place.detachedMark
    caret = place.unknown ? nil : place.selection.location
  }

  mutating func match(_ destination: Destination) -> Location? {
    guard case .active(let here) = destination, here.pid == pid, here.app == app,
      ObjectIdentifier(here.client) == client, here.clicks == clicks
    else { return nil }
    // A disjoint range may disappear. A new one is a change of context.
    if let other = here.detachedMark, other != detachedMark { return nil }
    if detachedMark != nil && here.unknown { return nil }
    detachedMark = here.detachedMark
    if !here.unknown {
      if let caret, caret != here.selection.location { return nil }
      caret = here.selection.location
    }
    return here
  }
}

/// Neither the right-Option path nor the writer requires a document reader.
protocol FocusedClient: AnyObject {
  func destination() -> Destination
  func submit(_ value: String, at place: Location) -> Bool
  func present(_ title: String, _ detail: String, draft: Draft?, expires: TimeInterval?)
  func recording(_ shortcut: Shortcut)
  func motion(_ level: Int)
  func hide()
}

/// Optional, one-way notifications. No response is used to decide whether
/// to start, stop, type or deliver. No queue or history of text or key events.
final class InputEvents {
  enum Event {
    case started, disconnected, privateField
    case submitted(String, Location, AnyObject)
    case appeared(AnyObject)
    case leaving(AnyObject)
    case closed(AnyObject)
    case selection(AnyObject, deleting: Bool)
    case composing(AnyObject, Location)
    case ended(AnyObject, committed: Bool)
  }

  var observe: ((Event) -> Void)?
  func send(_ event: @autoclosure () -> Event) { observe?(event()) }
}
