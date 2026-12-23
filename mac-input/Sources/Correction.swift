import AppKit
import Carbon
import NaturalLanguage

/// A reader is restricted to one previously verified insertion. No keystroke data.
protocol EditReader: AnyObject {
  func selection(for origin: Anchor) -> NSRange?
  func documentLength(for origin: Anchor) -> Int?
  func read(_ range: NSRange, for origin: Anchor) -> String?
  func field(for window: EditWindow) -> FieldObservation?
}

extension EditReader {
  func field(for window: EditWindow) -> FieldObservation? { nil }
}

/// Optional delivery of change notifications from the *same* editor, even if another
/// keyboard owns the IMK session. The callback carries no key or document content.
enum EditSignal { case selection, content, lost }
protocol FieldObservation: EditReader {
  func start(_ changed: @escaping (EditSignal) -> Void) -> Bool
  func stop()
}

/// One stable local replacement. Selections and deletion are evidence of intent, never labels.
struct Replacement: Equatable {
  let old: String
  let new: String

  static func find(original: String, current: String, highlight: NSRange?, caret: Int) -> Self? {
    guard let change = Change.between(original, current), !change.old.isEmpty,
      change.old.count <= 6, change.new.count <= 6,
      (change.old + change.new).utf16.allSatisfy({ !Draft.protected.contains($0) })
    else { return nil }
    let prefix = zip(original.utf16, current.utf16).prefix { $0 == $1 }.count
    let delta = current.utf16.count - original.utf16.count
    var span = NSRange(location: prefix, length: change.old.utf16.count)
    if let chosen = highlight {
      guard chosen.location >= 0, (1...6).contains(chosen.length),
        chosen.location <= original.utf16.count - chosen.length,
        chosen.location <= prefix, NSMaxRange(chosen) >= NSMaxRange(span),
        caret == NSMaxRange(chosen) + delta
      else { return nil }
      span = chosen
    } else {
      // The other keyboard may own the entire selection/deletion. On return, accept only an
      // equal-width change with the caret just after it and unchanged context on both sides.
      guard delta == 0, prefix > 0, NSMaxRange(span) < original.utf16.count,
        caret == NSMaxRange(span)
      else { return nil }
    }
    let length = span.length + delta
    guard (1...6).contains(length), let before = Range(span, in: original),
      let after = Range(NSRange(location: span.location, length: length), in: current)
    else { return nil }
    let old = String(original[before])
    let new = String(current[after])
    guard WordBook.accepts(old), WordBook.accepts(new), old != new,
      (old + new).utf16.allSatisfy({ !Draft.protected.contains($0) }),
      original.utf16.count - old.utf16.count >= 2
    else { return nil }
    // A common correction is to replace just the last character of a word. Use the
    // local tokenizer only inside our own result. Never learn a standalone global substitution.
    if new.count == 1 && old.count == 1 {
      let t = NLTokenizer(unit: .word)
      t.setLanguage(.simplifiedChinese)
      t.string = current
      let token = t.tokenRange(at: after.lowerBound)
      let range = NSRange(token, in: current)
      if (2...6).contains(range.length), range.length + 2 <= original.utf16.count,
        let same = Range(range, in: original), token.contains(after.lowerBound)
      {
        let left = String(original[same])
        let right = String(current[token])
        if WordBook.accepts(left), WordBook.accepts(right),
          (left + right).utf16.allSatisfy({ !Draft.protected.contains($0) })
        {
          return Self(old: left, new: right)
        }
      }
    }
    return Self(old: old, new: new)
  }
}

/// Anchored at the original cursor. Never widen a read past the end of our own insertion.
/// A replacement longer than the original, a new paragraph or an ambiguous edit is discarded.
struct EditWindow {
  let origin: Anchor
  let original: String
  let size: Int
  let born: TimeInterval
  private(set) var highlight: NSRange?
  private(set) var sawDeletion = false
  private(set) var proposal: Replacement?

  init?(origin: Anchor, original: String, born: TimeInterval, reader: EditReader) {
    let length = original.utf16.count
    guard (3...160).contains(length), !original.contains(where: \.isNewline),
      reader.selection(for: origin) == NSRange(location: origin.location + length, length: 0),
      let size = reader.documentLength(for: origin),
      (origin.location + length...Int.max - 4096).contains(size),
      let copy = reader.read(NSRange(location: origin.location, length: length), for: origin),
      copy.utf16.elementsEqual(original.utf16)
    else { return nil }
    self.origin = origin
    self.original = original
    self.size = size
    self.born = born
  }

  func valid(_ now: TimeInterval) -> Bool { now >= born && now - born < 45 }

  mutating func selected(_ range: NSRange) -> Bool {
    guard (0...6).contains(range.length), range.location >= origin.location,
      range.location <= origin.location + original.utf16.count - range.length
    else { return false }
    if range.length > 0 {
      let local = NSRange(location: range.location - origin.location, length: range.length)
      guard let part = Range(local, in: original), WordBook.accepts(String(original[part])) else {
        return false
      }
      highlight = local
      sawDeletion = false
      proposal = nil
    }
    return true
  }

  /// Return false to drop the receipt immediately. Never persist a deletion or composition.
  mutating func update(_ reader: EditReader, now: TimeInterval) -> Bool {
    proposal = nil
    guard valid(now), let range = reader.selection(for: origin), selected(range) else {
      return false
    }
    if range.length > 0 { return true }
    guard let count = reader.documentLength(for: origin), count >= 0, count <= size,
      count >= size - 6
    else { return false }
    let difference = size - count
    if difference > 0 && highlight == nil { return false }
    let length = original.utf16.count - difference
    let caret = range.location - origin.location
    guard length > 0, caret <= length,
      let current = reader.read(
        NSRange(location: origin.location, length: length), for: origin),
      current.utf16.count == length
    else { return false }
    if current == original {
      if sawDeletion {
        highlight = nil
        sawDeletion = false
      }
      return true
    }
    if let highlight, caret == highlight.location, highlight.length == difference,
      let span = Range(highlight, in: original),
      original.replacingCharacters(in: span, with: "") == current
    {
      sawDeletion = true
      return true
    }
    proposal = Replacement.find(
      original: original, current: current, highlight: highlight, caret: caret)
    return proposal != nil
  }
}

/// Only opt-in, local words can be saved. Two separate dictations must have the same edit.
/// One-off corrections are bounded to this connection. No sentence, keystroke or training log.
final class EditLearning {
  static let preference = "learnShortCorrections.v1"
  let book: WordBook
  var enabled = false {
    didSet {
      if enabled {
        events?.observe = { [weak self] in self?.receive($0) }
      } else {
        events?.observe = nil
        reset()
      }
    }
  }
  private var seen: [Replacement] = []
  private(set) var accepted = 0
  private(set) var window: EditWindow?
  private weak var input: EditReader?
  private var field: FieldObservation?
  private var contentChanged = false
  private var composing = false
  private var reader: EditReader? { field ?? input }
  private var expiry: Timer?
  private var query: Timer?
  private var settle: Timer?
  private var generation = 0
  var clock: () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
  var changed: (() -> Void)?
  private var listener: NSObjectProtocol?
  private weak var events: InputEvents?
  init(_ words: WordBook, events: InputEvents? = nil) {
    book = words
    self.events = events
  }

  // Only an exact, already submitted insertion can open a learning window.
  // Never sample a previous edit or access a field on a start/stop request.
  private func receive(_ event: InputEvents.Event) {
    guard enabled else { return }
    switch event {
    case .privateField, .started: close()
    case .disconnected: reset()
    case .submitted(let text, let here, let source):
      guard let reader = source as? EditReader, let origin = here.anchor else {
        close()
        return
      }
      inserted(text, at: origin, in: reader)
    case .appeared(let source):
      if let reader = source as? EditReader { appeared(reader) }
    case .leaving(let source):
      if let reader = source as? EditReader { leaving(reader) }
    case .closed(let source):
      if let reader = source as? EditReader { clientClosed(reader) }
    case .selection(let source, let deleting):
      if let reader = source as? EditReader { selectionChanged(reader, deleting: deleting) }
    case .composing(let source, let place):
      if let reader = source as? EditReader { beginComposition(reader, at: place) }
    case .ended(let source, let committed):
      if let reader = source as? EditReader { endComposition(reader, committed: committed) }
    }
  }

  func reset() {
    close()
    seen.removeAll()
    accepted = 0
  }
  func close() {
    generation &+= 1
    field?.stop()
    field = nil
    contentChanged = false
    composing = false
    expiry?.invalidate()
    query?.invalidate()
    settle?.invalidate()
    expiry = nil
    query = nil
    settle = nil
    window = nil
    input = nil
    if let listener { NSWorkspace.shared.notificationCenter.removeObserver(listener) }
    listener = nil
  }
  private func later(_ interval: TimeInterval, _ body: @escaping (EditLearning) -> Void) -> Timer {
    let version = generation
    let timer = Timer(timeInterval: interval, repeats: false) { [weak self] _ in
      if let self, self.enabled, self.generation == version { body(self) }
    }
    RunLoop.main.add(timer, forMode: .common)
    return timer
  }

  func inserted(_ value: String, at origin: Anchor, in host: EditReader) {
    close()
    guard enabled, !IsSecureEventInputEnabled(), (3...160).contains(value.utf16.count) else {
      return
    }
    input = host
    let start = clock()
    query = later(0.13) { owner in
      guard let host = owner.input, owner.clock() - start < 1 else {
        owner.close()
        return
      }
      owner.arm(value, at: origin, in: host)
    }
  }

  func arm(_ value: String, at origin: Anchor, in host: EditReader) {
    close()
    guard enabled, !IsSecureEventInputEnabled(),
      let bound = EditWindow(origin: origin, original: value, born: clock(), reader: host)
    else { return }
    input = host
    window = bound
    expiry = later(45) { $0.close() }
    listener = NSWorkspace.shared.notificationCenter.addObserver(
      forName: NSWorkspace.didDeactivateApplicationNotification, object: nil, queue: .main
    ) { [weak self] event in
      if let app = event.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
        app.processIdentifier == origin.pid
      {
        self?.close()
      }
    }
    // With no permission or no precise field/range support the normal IMK path suffices.
    // Require both APIs to agree on the just-inserted range, caret, document size and text.
    if let candidate = host.field(for: bound) {
      let version = generation
      guard
        let verified = EditWindow(
          origin: origin, original: value, born: bound.born, reader: candidate),
        verified.size == bound.size, version == generation,
        candidate.start({ [weak self] event in
          guard let self, self.generation == version, self.field != nil else { return }
          self.fieldChanged(event)
        }), version == generation
      else {
        candidate.stop()
        return
      }
      field = candidate
    }
  }

  // Our own IMK session supplies the selection synchronously. Do not race a
  // delayed accessibility notification from the previous state of this field.
  private func useInputReader() {
    field?.stop()
    field = nil
    contentChanged = false
  }

  /// Freeze the pre-edit selection while our own pinyin buffer is being built.
  /// A pronunciation, interim marked text or cancellation is never a saved edit.
  func beginComposition(_ host: EditReader, at place: Location? = nil) {
    guard enabled, input === host, var bound = window, !composing else { return }
    if let place,
      place.app != bound.origin.app || place.pid != bound.origin.pid
        || ObjectIdentifier(place.client) != bound.origin.client
    {
      close()
      return
    }
    guard !IsSecureEventInputEnabled(), bound.valid(clock()),
      let selected = place?.selection ?? host.selection(for: bound.origin),
      bound.selected(selected)
    else {
      close()
      return
    }
    useInputReader()
    query?.invalidate()
    settle?.invalidate()
    window = bound
    composing = true
  }
  func endComposition(_ host: EditReader, committed: Bool) {
    guard enabled, composing, input === host else { return }
    composing = false
    if committed {
      query?.invalidate()
      query = later(0.16) { $0.sample() }
    }
  }
  func appeared(_ host: EditReader) {
    guard enabled, !composing, window != nil, field == nil, input === host else { return }
    query?.invalidate()
    query = later(0.2) { $0.sample() }
  }
  /// A keyboard switch pauses the IMK reader completely. Recheck only if the same
  /// controller gets its client back. Do not ask the other input source for text.
  func leaving(_ host: EditReader) {
    guard enabled, input === host else { return }
    if field != nil { return }
    query?.invalidate()
    settle?.invalidate()
    if var bound = window, let selection = host.selection(for: bound.origin) {
      guard bound.selected(selection) else {
        close()
        return
      }
      window = bound
    } else if window == nil {
      close()
    }
  }
  func clientClosed(_ host: EditReader) {
    if input === host && field == nil { close() }
  }
  func selectionChanged(_ host: EditReader, deleting: Bool = false) {
    guard enabled, !composing, field == nil || deleting, var bound = window, input === host else {
      return
    }
    guard !IsSecureEventInputEnabled(), bound.valid(clock()),
      let range = host.selection(for: bound.origin), bound.selected(range)
    else {
      close()
      return
    }
    if deleting && range.length > 0 { useInputReader() }
    window = bound
    appeared(host)
  }

  private func fieldChanged(_ event: EditSignal) {
    if composing && event != .lost { return }
    guard event != .lost, enabled, !IsSecureEventInputEnabled(), var bound = window,
      bound.valid(clock()),
      let field, let selection = field.selection(for: bound.origin)
    else {
      close()
      return
    }
    query?.invalidate()
    settle?.invalidate()
    // Wait out temporary pinyin composition. Only inspect a completed edit that
    // followed a selection within the insertion. Never sample an intervening keyboard.
    if event == .content {
      guard bound.highlight != nil else {
        close()
        return
      }
      contentChanged = true
    }
    // The caret can extend past our original end while the replacement is still
    // marked. Use only lengths in that case and wait for the next notification.
    if let highlight = bound.highlight, selection.length == 0,
      let n = field.documentLength(for: bound.origin), n > bound.size
    {
      let offset = selection.location - bound.origin.location
      guard n - bound.size <= 32, offset >= highlight.location,
        offset <= NSMaxRange(highlight) + (n - bound.size)
      else {
        close()
        return
      }
      return
    }
    if !contentChanged || selection.length == 0 {
      guard bound.selected(selection) else {
        close()
        return
      }
      window = bound
    }
    guard contentChanged, selection.length == 0 else { return }
    query = later(0.45) { owner in
      // A composing IME may temporarily insert several Latin letters in place of
      // one character. Ignore longer text rather than reading or saving the draft.
      guard let bound = owner.window, let field = owner.field,
        let n = field.documentLength(for: bound.origin)
      else {
        owner.close()
        return
      }
      if n <= bound.size { owner.sample() }
    }
  }

  func sample() {
    guard enabled, !IsSecureEventInputEnabled(), var bound = window, let reader,
      field == nil || bound.highlight != nil,
      bound.update(reader, now: clock())
    else {
      close()
      return
    }
    window = bound
    settle?.invalidate()
    if bound.proposal != nil {
      settle = later(2) { $0.finish() }
    }
  }
  func finish() {
    defer { close() }
    guard enabled, !IsSecureEventInputEnabled(), var bound = window, let reader,
      let candidate = bound.proposal, bound.update(reader, now: clock()),
      bound.proposal == candidate
    else { return }
    accepted += 1
    guard candidate.new.count >= 2 else { return }
    if seen.contains(candidate) {
      if !book.terms.contains(candidate.new), book.terms.count < 100 {
        do { try book.remember(candidate.new) } catch { return }
      }
      seen.removeAll { $0.old == candidate.old || $0.new == candidate.new }
    } else {
      seen.removeAll { $0.old == candidate.old }
      seen.append(candidate)
      if seen.count > 48 { seen.removeFirst() }
    }
    changed?()
  }
  deinit { close() }
}

// The learning adapter is the only consumer of document access.
extension Location {
  var anchor: Anchor? {
    guard detachedMark == nil else { return nil }
    return Anchor(client: client, app: app, pid: pid, selected: selection)
  }
}

extension SilentInputController: EditReader {
  private func location() -> Location? {
    guard let place = editingLocation(ownMark: nil), place.detachedMark == nil,
      place.selection.location != NSNotFound
    else {
      return nil
    }
    return place
  }
  func selection(for origin: Anchor) -> NSRange? {
    guard let here = location(), here.app == origin.app, here.pid == origin.pid,
      ObjectIdentifier(here.client) == origin.client
    else { return nil }
    return here.selection
  }
  func documentLength(for origin: Anchor) -> Int? {
    guard selection(for: origin) != nil, let client = client(),
      client.responds(to: NSSelectorFromString("length"))
    else { return nil }
    let count = client.length()
    return count >= 0 && count != NSNotFound ? count : nil
  }
  func field(for window: EditWindow) -> FieldObservation? {
    guard selection(for: window.origin) != nil else { return nil }
    return ObservedField(window)
  }
  func read(_ range: NSRange, for origin: Anchor) -> String? {
    guard let client = client(),
      client.responds(to: NSSelectorFromString("stringFromRange:actualRange:")),
      selection(for: origin) != nil, range.location == origin.location,
      (1...160).contains(range.length)
    else { return nil }
    var actual = NSRange(location: NSNotFound, length: 0)
    guard let result = client.string(from: range, actualRange: &actual), actual == range else {
      return nil
    }
    return result
  }
}
