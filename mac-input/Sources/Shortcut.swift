import AppKit

enum KeyboardLanguage: String {
  case pinyin = "中"
  case english = "英"
  var label: String { self == .pinyin ? "中文拼音" : "英文直输" }
}

/// Key codes are interpreted by the active input method and its own settings window only.
struct Shortcut: Equatable {
  let code: UInt16
  let modifiers: NSEvent.ModifierFlags
  private static let mask: NSEvent.ModifierFlags = [.control, .option, .shift, .command]
  private static let names: [UInt16: String] = [
    0: "A", 1: "S", 2: "D", 3: "F", 4: "H", 5: "G", 6: "Z", 7: "X", 8: "C", 9: "V", 11: "B",
    12: "Q", 13: "W", 14: "E", 15: "R", 16: "Y", 17: "T", 18: "1", 19: "2", 20: "3", 21: "4",
    22: "6", 23: "5", 25: "9", 26: "7", 28: "8", 29: "0", 31: "O", 32: "U", 34: "I", 35: "P",
    36: "↩", 37: "L", 38: "J", 40: "K", 45: "N", 46: "M", 49: "空格",
    122: "F1", 120: "F2", 99: "F3", 118: "F4", 96: "F5", 97: "F6", 98: "F7",
    100: "F8", 101: "F9", 109: "F10", 103: "F11", 111: "F12",
  ]
  private static let preference = "dictationShortcut.v2"
  static let standard = Shortcut(code: 61, flags: [])!
  var modifierTap: Bool { code == 61 }

  init?(code: UInt16, flags: NSEvent.ModifierFlags) {
    let key: UInt16 = code == 76 ? 36 : code
    let f = flags.intersection(Self.mask)
    if key == 61 && f.isEmpty {
      self.code = key
      modifiers = []
      return
    }
    guard Self.names[key] != nil, !f.contains(.command),
      !f.intersection([.control, .option]).isEmpty || key >= 96,
      !(key == 49 && [.control, [.control, .option], [.option]].contains(f))
    else { return nil }
    self.code = key
    modifiers = f
  }

  var label: String {
    if modifierTap { return "右 Option ⌥" }
    return (modifiers.contains(.control) ? "⌃" : "") + (modifiers.contains(.option) ? "⌥" : "")
      + (modifiers.contains(.shift) ? "⇧" : "") + Self.names[code]!
  }

  func store(in defaults: UserDefaults) {
    defaults.set([Int(code), Int(modifiers.rawValue)], forKey: Self.preference)
  }
  static func load(_ defaults: UserDefaults) -> Self {
    guard let pair = defaults.array(forKey: preference) as? [Int], pair.count == 2,
      let code = UInt16(exactly: pair[0]), let raw = UInt(exactly: pair[1]),
      let match = Self(code: code, flags: NSEvent.ModifierFlags(rawValue: raw))
    else { return standard }
    return match
  }
}

/// The IMK keyboard mask delivers changes on press and release. A shortcut is a
/// *tap*: no other modifier, character, mouse press or key repeat may intervene.
struct ModifierTap {
  private var pressed: TimeInterval?
  private static let mask: NSEvent.ModifierFlags = [.option, .command, .shift, .control, .function]
  mutating func reset() { pressed = nil }
  mutating func receive(_ event: NSEvent, shortcut: Shortcut) -> Bool {
    process(
      event.type, code: event.keyCode, flags: event.modifierFlags,
      time: event.timestamp, shortcut: shortcut)
  }
  mutating func process(
    _ type: NSEvent.EventType, code: UInt16, flags: NSEvent.ModifierFlags,
    time: TimeInterval, shortcut: Shortcut = .standard
  ) -> Bool {
    guard shortcut.modifierTap, type == .flagsChanged, code == shortcut.code else {
      reset()
      return false
    }
    let relevant = flags.intersection(Self.mask)
    if relevant == .option {
      if pressed == nil { pressed = time }
      return false
    }
    defer { reset() }
    guard relevant.isEmpty, let pressed else { return false }
    return time >= pressed && time - pressed <= 0.75
  }
}

enum Key: Equatable {
  case record, escape, passthrough
  static func value(code: UInt16, flags: NSEvent.ModifierFlags, shortcut: Shortcut = .standard)
    -> Key
  {
    if code == 53 && flags.intersection([.command, .option, .control, .shift]).isEmpty {
      return .escape
    }
    if !shortcut.modifierTap && Shortcut(code: code, flags: flags) == shortcut { return .record }
    return .passthrough
  }
}
