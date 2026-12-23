import AppKit
import Carbon

protocol TypingClient: AnyObject {
  func rect() -> NSRect?
  func submit(_ value: String, at place: Location) -> Bool
  func supportsPreedit(_ place: Location) -> Bool
  func selectedText(_ range: NSRange) -> String?
  func finishSelection(_ text: String)
  func discardMark()
  func editingLocation(ownMark: NSRange?) -> Location?
  func mark(_ text: String, cursor: Int) -> NSRange?
}

/// One pinyin buffer per active IMK session. Never delete a selection speculatively.
/// When replacing text the original stays selected until a candidate is chosen.
final class Typing {
  private struct Target {
    let app: String
    let pid: Int32
    let client: ObjectIdentifier
    let range: NSRange
    let clicks: UInt32
    let detachedMark: NSRange?
    var unresolved: Bool { range.location == NSNotFound }
    func owns(_ place: Location) -> Bool {
      place.pid == pid && place.app == app && ObjectIdentifier(place.client) == client
    }
    init(_ location: Location) {
      app = location.app
      pid = location.pid
      client = ObjectIdentifier(location.client)
      range = location.selection
      clicks = location.clicks
      detachedMark = location.detachedMark
    }
  }
  private weak var host: TypingClient?
  private weak var hub: Hub?
  private var target: Target?
  private var inline = false
  private var preserved: String?
  private var mark: NSRange?
  private var pendingMark: NSRange?
  private var revision = 0
  #if RIME_TRIAL
    private let buffer = RimeBuffer()
  #else
    private var buffer = PinyinBuffer()
  #endif
  private lazy var bar = PinyinBar()
  private var editing = false
  var active: Bool { target != nil }
  init(_ client: TypingClient) { host = client }
  private static var available: Bool {
    #if RIME_TRIAL
      if RimeRuntime.shared.ready { return true }
    #endif
    return PinyinLexicon.shared.count > 0
  }
  private static func usable(_ range: NSRange) -> Bool {
    range.location >= 0 && range.location < Int.max - 4096 && range.length >= 0
      && range.length <= Int.max - range.location
  }

  private func containsSelection(_ place: Location, in span: NSRange) -> Bool {
    place.selection == span
      || (place.selection.length == 0
        && place.selection.location >= span.location
        && place.selection.location <= NSMaxRange(span))
  }

  /// An editor can report the previous marked range until its next event. Accept
  /// only the requested span in the original client, never a different mark.
  private func matches() -> Bool { currentLocation() != nil }

  private func currentLocation() -> Location? {
    guard let target, let host else { return nil }
    if let pendingMark, let place = host.editingLocation(ownMark: pendingMark),
      target.owns(place), containsSelection(place, in: pendingMark)
    {
      mark = pendingMark
      self.pendingMark = nil
      return place
    }
    guard let place = host.editingLocation(ownMark: mark), target.owns(place) else { return nil }
    if let other = place.detachedMark, other != target.detachedMark { return nil }
    if target.detachedMark != nil && place.clicks != target.clicks { return nil }
    if target.unresolved {
      // Even a client without TSM document access supports insertion at its
      // own selection. Drop the buffer after an intervening pointer press.
      guard place.clicks == target.clicks else { return nil }
      if place.unknown { return place }
      // Do not replace a selected passage that was not known on the first key.
      guard Self.usable(place.selection), place.selection.length == 0 else { return nil }
      self.target = Target(place)
      return place
    }
    if let mark { return containsSelection(place, in: mark) ? place : nil }
    return place.selection == target.range ? place : nil
  }

  private func complete(_ word: String?) {
    guard !editing, active else { return }
    let place = currentLocation()
    let oldMark = mark
    let original = target
    let saved = preserved
    preserved = nil
    target = nil
    mark = nil
    pendingMark = nil
    revision &+= 1
    buffer.reset()
    bar.hide()
    guard let host else { return }
    editing = true
    defer { editing = false }
    var committed = false
    if let place {
      if let word {
        committed = host.submit(word, at: place)
      } else if let saved, oldMark != nil {
        host.finishSelection(saved)
      } else if let oldMark {
        _ = host.mark("", cursor: 0)
        // Some hosts ignore an empty setMarkedText. An empty commit may
        // discard only this still-marked span in the original editor.
        if let place = host.editingLocation(ownMark: oldMark), original?.owns(place) == true,
          containsSelection(place, in: oldMark)
        {
          host.discardMark()
        }
      }
    }
    hub?.events.send(.ended(host, committed: committed))
    hub = nil
  }

  func cancel() { complete(nil) }

  private func accept(_ index: Int? = nil, after: String = "") {
    guard let hub else {
      cancel()
      return
    }
    if buffer.visible.isEmpty {
      complete(buffer.display + after)
    } else if let word = buffer.choose(index, terms: hub.words.terms) {
      complete(word + after)
    } else {
      show()
    }
  }

  private func show(starting: Bool = false) {
    guard let host, buffer.active, starting || matches(), let target else {
      cancel()
      return
    }
    revision &+= 1
    let shown = revision
    // Use native composition for editing keys where supported, otherwise
    // keep a private buffer. A protected short selection stays visible
    // as itself while its replacement is composed in the candidate bar.
    if starting && inline && hub?.protectSelection == true && !target.unresolved
      && (1...16).contains(target.range.length),
      let text = host.selectedText(target.range), text.utf16.count == target.range.length,
      !text.contains(where: { $0.isNewline }), !text.contains("\u{fffc}"), matches()
    {
      editing = true
      preserved = text
      let echo = host.mark(text, cursor: text.utf16.count)
      editing = false
      if echo == target.range { mark = echo } else { pendingMark = target.range }
    }
    if inline && !target.unresolved && target.range.length == 0 {
      let expected = NSRange(location: target.range.location, length: buffer.display.utf16.count)
      editing = true
      let echo = host.mark(buffer.display, cursor: buffer.position)
      editing = false
      if echo == expected {
        mark = expected
        pendingMark = nil
      } else {
        pendingMark = expected
      }
    }
    let position = host.rect()
    // Refresh once after layout, without committing, reading text or opening a
    // stale panel if a newer key, cancellation or focus switch intervenes.
    if starting || pendingMark != nil || position == nil {
      DispatchQueue.main.async { [weak self] in
        guard let self, self.revision == shown, self.active, self.matches() else {
          return
        }
        self.bar.reposition(at: self.host?.rect())
      }
    }
    bar.show(buffer, raw: preserved != nil || mark == nil || pendingMark != nil, at: position) {
      [weak self] row in
      guard let self, self.active, self.matches() else {
        self?.cancel()
        return
      }
      if row < 0 {
        self.buffer.page(row == -1 ? -1 : 1)
        self.show()
      } else {
        self.accept(row)
      }
    }
  }

  func handle(_ event: NSEvent, hub: Hub) -> Bool {
    guard let host, !editing, event.type == .keyDown else { return false }
    guard hub.keyboard == .pinyin else {
      cancel()
      return false
    }
    let flags = event.modifierFlags
    guard flags.intersection([.command, .control, .option, .capsLock]).isEmpty else {
      cancel()
      return false
    }
    if active && !matches() { cancel() }
    let key = event.keyCode
    if active {
      switch key {
      case 53:
        cancel()
        return true
      case 51, 117:
        if key == 117 {
          // Forward Delete must never reach the document while composing.
          if buffer.displayCaret == buffer.display.count { return true }
          #if RIME_TRIAL
            buffer.move(1, terms: hub.words.terms)
          #else
            buffer.move(1)
          #endif
        }
        buffer.erase(terms: hub.words.terms)
        if !buffer.active { cancel() } else { show() }
        return true
      case 49:
        accept()
        return true
      case 36, 76:
        complete(buffer.display)
        return true
      case 123, 124:
        #if RIME_TRIAL
          buffer.move(key == 123 ? -1 : 1, terms: hub.words.terms)
        #else
          buffer.move(key == 123 ? -1 : 1)
        #endif
        show()
        return true
      case 125, 126:
        buffer.step(key == 126 ? -1 : 1)
        show()
        return true
      case 24, 30, 121, 27, 33, 116:
        buffer.page([24, 30, 121].contains(key) ? 1 : -1)
        show()
        return true
      default: break
      }
    }
    var chars = event.characters ?? ""
    if chars.isEmpty, !flags.contains(.shift), let plain = event.charactersIgnoringModifiers,
      plain.utf8.count == 1, let letter = plain.first, ("a"..."z").contains(letter)
    {
      chars = plain
    }
    if active, let digit = Int(chars), (1...PinyinBuffer.pageSize).contains(digit) {
      if digit <= buffer.visible.count { accept(digit - 1) }
      return true
    }
    if let punctuation = [",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "：", "\\": "、"][
      chars]
    {
      if active {
        accept(after: punctuation)
      } else {
        guard let place = host.editingLocation(ownMark: nil),
          place.unknown || Self.usable(place.selection)
        else { return false }
        return host.submit(punctuation, at: place)
      }
      return true
    }
    guard !flags.contains(.shift), chars.utf8.count == 1, let letter = chars.first,
      ("a"..."z").contains(letter) || (active && letter == "'")
    else {
      cancel()
      return false
    }
    let starting = !active
    if starting {
      guard let position = host.editingLocation(ownMark: nil),
        Self.usable(position.selection) || position.unknown,
        Self.available
      else { return false }
      self.hub = hub
      target = Target(position)
      // A detached mark belongs to neither the new syllable nor the new caret.
      // Keep this buffer private until the user commits the replacement.
      inline = position.detachedMark == nil && host.supportsPreedit(position)
      #if RIME_TRIAL
        buffer.begin(replacing: Self.usable(position.selection) ? position.selection.length : 0)
      #endif
      if Self.usable(position.selection) { hub.events.send(.composing(host, position)) }
    }
    buffer.type(letter, terms: hub.words.terms)
    show(starting: starting)
    return true
  }
}
