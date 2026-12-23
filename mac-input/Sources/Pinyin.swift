import Foundation

/// All roman input stays in this process. A choice may convert a prefix and leave
/// the rest for the next space/number. consumed is an ASCII offset into the typed keys.
struct HanziChoice: Equatable {
  let text: String
  let consumed: Int
}

final class PinyinLexicon {
  private struct Entry {
    let text: String
    let weight: Double
    let boundaries: UInt64
  }
  private struct Path {
    let text: String
    let weight: Double
  }

  static let shared: PinyinLexicon = {
    #if VERIFICATION && !RIME_TRIAL
      let url = Bundle.main.executableURL!.deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("data/ime/pinyin/pinyin_simp.dict.yaml")
    #else
      let url = Bundle.main.resourceURL!.appendingPathComponent("Pinyin/pinyin_simp.dict.yaml")
    #endif
    return PinyinLexicon(contentsOf: url)
  }()
  private var entries: [String: [Entry]] = [:]
  private var shortcuts: [String: [Entry]] = [:]
  private var personal: [String: [Entry]] = [:]
  private var words: [String] = []
  private(set) var count = 0
  private var longest = 0

  init(contentsOf url: URL) {
    guard let content = try? String(contentsOf: url, encoding: .utf8) else { return }
    var body = false
    for row in content.split(separator: "\n") {
      if !body {
        body = row == "..."
        continue
      }
      let cells = row.split(separator: "\t")
      guard cells.count == 3, let frequency = Double(cells[2]), frequency >= 0,
        cells[0].unicodeScalars.allSatisfy({
          (0x3400...0x9fff).contains($0.value) || $0.value == 0x3007
        })
      else { continue }
      let sounds = cells[1].split(separator: " ")
      guard sounds.count == cells[0].count, let final = sounds.last else { continue }
      let spelling = sounds.joined()
      guard spelling.utf8.count <= 32, spelling.utf8.allSatisfy({ (97...122).contains($0) }) else {
        continue
      }
      let entry = Entry(
        text: String(cells[0]), weight: log((frequency + 1) / 48_000_000),
        boundaries: Self.boundaries(sounds))
      longest = max(longest, spelling.utf8.count)
      entries[spelling, default: []].append(entry)
      // Initials and an incomplete final syllable are available only as keyboard candidates.
      let initials = String(sounds.compactMap(\.first))
      if sounds.count > 1 && initials != spelling { shortcuts[initials, default: []].append(entry) }
      if final.count > 1 {
        for cut in 1..<final.count {
          shortcuts[String(spelling.dropLast(cut)), default: []].append(entry)
        }
      }
      count += 1
    }
    for key in entries.keys { entries[key]!.sort(by: Self.better) }
    for key in shortcuts.keys {
      shortcuts[key] = Array(shortcuts[key]!.sorted(by: Self.better).prefix(12))
    }
  }

  private static func better(_ a: Entry, _ b: Entry) -> Bool {
    a.weight == b.weight ? a.text < b.text : a.weight > b.weight
  }
  private static func boundaries(_ sounds: [Substring]) -> UInt64 {
    var mask: UInt64 = 0
    var at = 0
    for sound in sounds {
      at += sound.utf8.count
      mask |= UInt64(1) << at
    }
    return mask
  }
  private func updateWords(_ terms: [String]) {
    if terms == words { return }
    personal.removeAll()
    words = terms
    for (n, word) in terms.prefix(100).enumerated() where WordBook.accepts(word) {
      guard let latin = word.applyingTransform(.toLatin, reverse: false)?.lowercased() else {
        continue
      }
      let normal = String(latin.map { "üǖǘǚǜ".contains($0) ? Character("v") : $0 })
        .folding(options: .diacriticInsensitive, locale: Locale(identifier: "zh_Hans"))
      let parts = normal.split(separator: " ")
      let spelling = parts.joined()
      guard !spelling.isEmpty, spelling.utf8.count <= 48,
        spelling.utf8.allSatisfy({ (97...122).contains($0) })
      else { continue }
      let item = Entry(
        text: word, weight: -0.2 - Double(n) * 0.001, boundaries: Self.boundaries(parts))
      personal[spelling, default: []].append(item)
      longest = max(longest, spelling.utf8.count)
    }
  }

  /// Bounded Viterbi search over complete words, preserving alternate homophones for manual edits.
  func choices(_ input: String, terms: [String] = []) -> [HanziChoice] {
    guard count > 0, !input.isEmpty, input.utf8.count <= 56 else { return [] }
    updateWords(terms)
    var letters: [UInt8] = []
    var offsets = [0]
    var cuts: UInt64 = 0
    for (i, s) in input.utf8.enumerated() {
      if s == 39 && !letters.isEmpty {
        cuts |= UInt64(1) << letters.count
        offsets[letters.count] = i + 1
      } else if (97...122).contains(s) {
        letters.append(s)
        offsets.append(i + 1)
      } else {
        return []
      }
    }
    let length = letters.count
    guard length > 0 else { return [] }
    let beam = 8
    var paths = [[Path]](repeating: [], count: length + 1)
    paths[0] = [Path(text: "", weight: 0)]
    var prefixes: [(Int, [Entry])] = []
    var completed: [Path] = []
    func prune(_ list: inout [Path]) {
      list.sort { $0.weight == $1.weight ? $0.text < $1.text : $0.weight > $1.weight }
      var used = Set<String>()
      var top: [Path] = []
      for path in list where used.insert(path.text).inserted {
        top.append(path)
        if top.count == beam { break }
      }
      list = top
    }
    for start in 0..<length where !paths[start].isEmpty {
      prune(&paths[start])
      for end in (start + 1)...min(length, start + longest) {
        let key = String(decoding: letters[start..<end], as: UTF8.self)
        if end == length && cuts == 0, let items = shortcuts[key] {
          for e in items {
            let head = paths[start][0]
            completed.append(Path(text: head.text + e.text, weight: head.weight + e.weight))
          }
        }
        let base = entries[key] ?? []
        var options = personal[key].map { $0 + base } ?? base
        if cuts != 0 {
          let local = (cuts >> start) & ((UInt64(1) << (end - start)) - 1) & ~UInt64(1)
          options = options.filter { ($0.boundaries & local) == local }
        }
        if options.isEmpty { continue }
        if start == 0 { prefixes.append((end, options)) }
        for prev in paths[start] {
          for e in options.prefix(beam) {
            paths[end].append(Path(text: prev.text + e.text, weight: prev.weight + e.weight))
          }
        }
      }
    }
    prune(&paths[length])
    prune(&completed)
    var result: [HanziChoice] = []
    var seen = Set<String>()
    func add(_ word: String, _ end: Int) {
      guard result.count < 100, seen.insert(word).inserted else { return }
      result.append(HanziChoice(text: word, consumed: offsets[end]))
    }
    let whole = prefixes.last.flatMap { $0.0 == length ? $0.1 : nil } ?? []
    // Prefer dictionary words over unlikely character-by-character paths. Keep
    // useful single-syllable choices close by when a word needs manual repair.
    let initialOnly = length == 1 && !"aoe".utf8.contains(letters[0])
    if initialOnly || paths[length].isEmpty {
      for path in completed.prefix(5) { add(path.text, length) }
    }
    if let best = paths[length].first { add(best.text, length) }
    for item in whole.prefix(8) { add(item.text, length) }
    if whole.isEmpty {
      for path in paths[length].prefix(3) { add(path.text, length) }
      for path in completed.prefix(1) { add(path.text, length) }
    }
    for (end, items) in prefixes.reversed() where end < length {
      for item in items.prefix(4) { add(item.text, end) }
    }
    for path in paths[length] { add(path.text, length) }
    for path in completed.prefix(4) { add(path.text, length) }
    for (end, items) in prefixes.reversed() {
      for item in items { add(item.text, end) }
    }
    for path in completed { add(path.text, length) }
    return result
  }
}

struct PinyinBuffer {
  static let pageSize = 5
  private(set) var raw = ""
  private(set) var cursor = 0
  private(set) var choices: [HanziChoice] = []
  private(set) var index = 0
  private var locked: [(text: String, keys: String)] = []
  var prefix: String { locked.map(\.text).joined() }
  var display: String { prefix + raw }
  var selected: Int { index % Self.pageSize }
  var offset: Int { index - selected }
  var visible: [HanziChoice] { Array(choices.dropFirst(offset).prefix(Self.pageSize)) }
  var active: Bool { !raw.isEmpty || !locked.isEmpty }
  var hasMore: Bool { offset + Self.pageSize < choices.count }
  var highlighted: String { choices.isEmpty ? display : prefix + choices[index].text }
  var position: Int { prefix.utf16.count + cursor }
  mutating func reset() { self = PinyinBuffer() }
  private mutating func refresh(_ terms: [String]) {
    choices = PinyinLexicon.shared.choices(raw, terms: terms)
    index = 0
  }
  mutating func type(_ character: Character, terms: [String]) {
    guard display.utf8.count < 56, character.isASCII,
      ("a"..."z").contains(character) || (character == "'" && cursor > 0)
    else { return }
    raw.insert(character, at: raw.index(raw.startIndex, offsetBy: cursor))
    cursor += 1
    refresh(terms)
  }
  mutating func erase(terms: [String]) {
    if cursor > 0 {
      raw.remove(at: raw.index(raw.startIndex, offsetBy: cursor - 1))
      cursor -= 1
    } else if let last = locked.popLast() {
      raw = last.keys + raw
      cursor = last.keys.count
    }
    if raw.isEmpty, let last = locked.popLast() {
      raw = last.keys
      cursor = raw.count
    }
    refresh(terms)
  }
  mutating func move(_ step: Int) { cursor = max(0, min(raw.count, cursor + step)) }
  mutating func step(_ step: Int) { index = max(0, min(choices.count - 1, index + step)) }
  mutating func page(_ direction: Int) {
    let at = offset + direction * Self.pageSize
    if choices.indices.contains(at) { index = at }
  }
  mutating func choose(_ item: Int? = nil, terms: [String]) -> String? {
    let n = item.map { offset + $0 } ?? index
    guard choices.indices.contains(n) else { return nil }
    let choice = choices[n]
    if choice.consumed == raw.count { return prefix + choice.text }
    locked.append((choice.text, String(raw.prefix(choice.consumed))))
    raw = String(raw.dropFirst(choice.consumed))
    cursor = raw.count
    refresh(terms)
    return nil
  }
}
