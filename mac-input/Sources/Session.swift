import Foundation

/// A scalar index into the unedited first choice. Never a numbered sentence.
struct MouthLetter: Codable, Equatable {
  let at: Int
  let value: String
}

/// The engine never receives the editor buffer. All ranges used by AppKit are UTF-16.
struct Piece: Codable, Equatable {
  let choices: [String]
  let suggestion: String?
  var more: [String]? = nil
  var letters: [MouthLetter]? = nil
  var marks: String? = nil  // Direct input only. One insertion code per Han character.

  // Slot 3 is permanently reserved for the separate mouth-reviewed suggestion.
  func value(_ index: Int) -> String? {
    if choices.indices.contains(index) { return choices[index] }
    if index == 3 { return suggestion }
    if index >= 4, let more, more.indices.contains(index - 4) { return more[index - 4] }
    return nil
  }
  var slots: [Int] {
    Array(choices.indices) + (suggestion == nil ? [] : [3]) + (more ?? []).indices.map { 4 + $0 }
  }

  var valid: Bool {
    let pool = choices + (more ?? [])
    guard (1...3).contains(choices.count), pool.count <= 108,
      Set(pool).count == pool.count, pool.allSatisfy({ Self.safe($0) })
    else { return false }
    guard let suggestion else { return true }
    let edits = zip(suggestion, choices[0]).filter { $0 != $1 }
    return Self.safe(suggestion) && !pool.contains(suggestion)
      && suggestion.count == choices[0].count && edits.count == 1
      && WordBook.accepts(String(edits[0].0)) && WordBook.accepts(String(edits[0].1))
  }

  private static func safe(_ text: String) -> Bool {
    !text.isEmpty && text.utf16.count <= 130
      && !text.unicodeScalars.contains {
        CharacterSet.controlCharacters.contains($0) || CharacterSet.newlines.contains($0)
      }
  }
}

struct Alternative: Equatable {
  let part: Int
  let index: Int
  let sentence: String
  let replacement: String?
}

struct Draft: Equatable {
  let pieces: [Piece]
  private(set) var indices: [Int]
  private(set) var position: Int
  private(set) var page = 0

  init?(_ pieces: [Piece]) {
    guard (1...12).contains(pieces.count), pieces.allSatisfy(\.valid) else { return nil }
    self.pieces = pieces
    indices = Array(repeating: 0, count: pieces.count)
    position = pieces.count - 1
  }

  var active: Piece { pieces[position] }
  var pages: Int { 1 + ((active.more?.count ?? 0) + 2) / 3 }
  var original: String { pieces.map { $0.choices[0] }.joined() }
  var text: String {
    zip(pieces, indices).map { piece, i in
      piece.value(i)!
    }.joined()
  }
  func itemIndex(_ row: Int) -> Int? {
    guard (0..<(page == 0 ? 4 : 3)).contains(row) else { return nil }
    let index = page == 0 ? row : 4 + 3 * (page - 1) + row
    return active.value(index) == nil ? nil : index
  }
  mutating func turn(_ step: Int) {
    page = min(max(0, page + step), pages - 1)
  }
  mutating func move(_ step: Int) {
    position = min(max(0, position + step), pieces.count - 1)
    page = Self.pageOf(indices[position])
  }
  private static func pageOf(_ slot: Int) -> Int {
    slot < 4 ? 0 : 1 + (slot - 4) / 3
  }
  @discardableResult mutating func select(_ n: Int) -> Bool {
    guard let index = itemIndex(n) else { return false }
    return selectAt(position, index)
  }
  @discardableResult mutating func selectAt(_ part: Int, _ index: Int) -> Bool {
    guard pieces.indices.contains(part), pieces[part].value(index) != nil else { return false }
    position = part
    indices[part] = index
    page = Self.pageOf(index)
    return true
  }

  /// Return only complete hypotheses, never splice the selected substring into another sentence.
  func alternatives(_ selection: NSRange) -> [Alternative] {
    guard selection.location >= 0, selection.location != NSNotFound,
      (0...8).contains(selection.length), selection.location <= text.utf16.count - selection.length
    else { return [] }
    if selection.length == 0 {
      return active.slots.map {
        Alternative(part: position, index: $0, sentence: active.value($0)!, replacement: nil)
      }
    }
    var start = 0
    for part in pieces.indices {
      let piece = pieces[part]
      let current = piece.value(indices[part])!
      let end = start + current.utf16.count
      defer { start = end }
      guard selection.location >= start && NSMaxRange(selection) <= end else { continue }
      let local = NSRange(location: selection.location - start, length: selection.length)
      guard let span = Range(local, in: current), WordBook.accepts(String(current[span])) else {
        return []
      }
      let prefix = current[..<span.lowerBound]
      let suffix = current[span.upperBound...]
      return piece.slots.compactMap { index in
        guard index != indices[part], let sentence = piece.value(index),
          sentence.utf16.count >= prefix.utf16.count + suffix.utf16.count,
          sentence.utf16.starts(with: prefix.utf16),
          sentence.utf16.suffix(suffix.utf16.count).elementsEqual(suffix.utf16)
        else { return nil }
        let range = NSRange(
          location: prefix.utf16.count,
          length: sentence.utf16.count - prefix.utf16.count - suffix.utf16.count)
        guard let middle = Range(range, in: sentence) else { return nil }
        let replacement = String(sentence[middle])
        guard replacement.isEmpty || WordBook.accepts(replacement) else { return nil }
        return Alternative(part: part, index: index, sentence: sentence, replacement: replacement)
      }
    }
    return []
  }
}

/// One request ID, one insertion point. Never transfer a late response to another client.
struct Anchor: Equatable {
  let client: ObjectIdentifier
  let app: String
  let pid: Int32
  let location: Int

  init?(client: AnyObject, app: String, pid: Int32, selected: NSRange) {
    guard !app.isEmpty, pid > 0, selected.location != NSNotFound,
      selected.location >= 0, selected.length == 0, selected.location < Int.max - 4096
    else { return nil }
    self.client = ObjectIdentifier(client)
    self.app = app
    self.pid = pid
    location = selected.location
  }

  func owns(_ range: NSRange, text: String) -> Bool {
    !text.isEmpty && range.location == location && range.length == text.utf16.count
  }
}

struct Command: Encodable {
  let op: String
  var id: String? = nil
}

struct Event: Decodable {
  let kind: String
  let id: String?
  let ticket: String?
  let code: String?
  let pieces: [Piece]?
  var level: Int? = nil
}

struct Session {
  enum Phase { case idle, waiting, recording, decoding, reviewing }
  private(set) var id: String?
  private(set) var phase = Phase.idle
  private(set) var draft: Draft?

  var active: Bool { id != nil }

  mutating func begin(direct: Bool) -> Command? {
    guard !active else { return nil }
    let key = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
    phase = .waiting
    id = key
    return Command(op: direct ? "direct" : "start", id: key)
  }

  mutating func stop() -> Command? {
    guard phase == .waiting || phase == .recording, let id else { return nil }
    phase = .decoding
    return Command(op: "stop", id: id)
  }

  mutating func accept(_ event: Event) -> Bool {
    guard let id, event.id == id else { return false }
    switch (event.kind, phase) {
    case ("recording", .waiting):
      phase = .recording
    case ("decoding", .recording), ("decoding", .decoding):
      phase = .decoding
    case ("result", .decoding):
      guard let pieces = event.pieces, let state = Draft(pieces) else {
        reset()
        return true
      }
      draft = state
      phase = .reviewing
    case ("discarded", _), ("rejected", _):
      reset()
    default: return false
    }
    return true
  }

  @discardableResult mutating func select(_ n: Int) -> Bool { draft?.select(n) == true }
  mutating func selectAt(_ part: Int, _ slot: Int) -> Bool { draft?.selectAt(part, slot) == true }
  mutating func move(_ n: Int) { draft?.move(n) }
  mutating func turn(_ n: Int) { draft?.turn(n) }

  mutating func reset() {
    phase = .idle
    id = nil
    draft = nil
  }

  mutating func cancel() -> Command? {
    defer { reset() }
    guard let id, phase != .reviewing else { return nil }
    return Command(op: "cancel", id: id)
  }
}

/// A single local change is only a suggestion for the user's review, never a training label.
struct Change: Equatable {
  let old: String
  let new: String

  static func between(_ input: String, _ output: String) -> Change? {
    guard !input.isEmpty, input != output, input.utf16.count <= 160, output.utf16.count <= 160
    else { return nil }
    let a = Array(input)
    let b = Array(output)
    let start = zip(a, b).prefix { $0 == $1 }.count
    let tail = zip(a.dropFirst(start).reversed(), b.dropFirst(start).reversed()).prefix { $0 == $1 }
      .count
    let from = String(a[start..<(a.count - tail)])
    let to = String(b[start..<(b.count - tail)])
    guard start + tail >= 2, from.count <= 6, WordBook.accepts(to),
      from.unicodeScalars.allSatisfy({ (0x4E00...0x9FFF).contains(Int($0.value)) })
    else { return nil }
    // An unchanged island between two edits is likely a rewrite.
    if from.count == to.count && zip(from, to).contains(where: { $0 == $1 }) { return nil }
    return Change(old: from, new: to)
  }

  /// The local editor may include surrounding characters, only when the user selected them.
  static func word(_ input: String, _ output: String, selection: NSRange) -> String? {
    guard let change = between(input, output) else { return nil }
    guard selection.length > 0 else { return change.new }
    guard selection.location >= 0, selection.length <= 8,
      selection.location <= output.utf16.count - selection.length,
      let range = Range(selection, in: output)
    else { return nil }
    let start = zip(input, output).prefix { $0 == $1 }.count
    let offset = String(output.prefix(start)).utf16.count
    guard selection.location <= offset, NSMaxRange(selection) >= offset + change.new.utf16.count
    else { return nil }
    let value = String(output[range])
    return WordBook.accepts(value) ? value : nil
  }
}

/// User-managed terms, including opted-in repeated corrections. No sentences or recordings.
final class WordBook {
  private let path: URL
  private(set) var terms: [String] = []
  static func accepts(_ value: String) -> Bool {
    (1...8).contains(value.count)
      && value.unicodeScalars.allSatisfy { (0x4E00...0x9FFF).contains(Int($0.value)) }
  }
  init(path: URL) {
    self.path = path
    if let data = try? Data(contentsOf: path), data.count <= 16384,
      let words = try? JSONDecoder().decode([String].self, from: data),
      words.count <= 100, words.allSatisfy(Self.accepts), Set(words).count == words.count
    {
      terms = words
    }
  }
  func matched(_ text: String) -> String? {
    terms.first { text.contains($0) }
  }
  func remember(_ value: String) throws {
    guard Self.accepts(value) else { throw CocoaError(.fileWriteInapplicableStringEncoding) }
    let updated = Array(([value] + terms.filter { $0 != value }).prefix(100))
    try persist(updated)
  }
  func remove(_ value: String) throws { try persist(terms.filter { $0 != value }) }
  func clear() throws { try persist([]) }
  private func persist(_ list: [String]) throws {
    let dir = path.deletingLastPathComponent()
    try FileManager.default.createDirectory(
      at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    if list.isEmpty {
      if FileManager.default.fileExists(atPath: path.path) {
        try FileManager.default.removeItem(at: path)
      }
    } else {
      try JSONEncoder().encode(list).write(to: path, options: .atomic)
      try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path.path)
    }
    terms = list
  }
}
