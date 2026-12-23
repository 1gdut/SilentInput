import Foundation

struct WordChoice: Equatable {
  let term: String
  let option: Alternative
  var label: String { "★ 个人词「\(term)」  \(option.sentence)" }
}

extension Piece {
  /// A favourite can break a one-character homophone tie between the visual top three.
  /// Never compose new text from a word, use the extra pool, or rewrite a protected fact.
  func preferred(_ words: [String]) -> String {
    let first = choices[0]
    guard !words.isEmpty, choices.count > 1 else { return first }
    // A deliberately saved single glyph can disambiguate a single-glyph utterance.
    // It is never a find-and-replace rule for the rest of a sentence.
    let solitary = first.trimmingCharacters(in: .punctuationCharacters).count == 1
    let terms = words.filter { (solitary || $0.count >= 2) && WordBook.accepts($0) }
    guard !terms.isEmpty else { return first }
    let source = Array(first.utf16)
    var winner: String?
    for other in choices.dropFirst() {
      let after = Array(other.utf16)
      guard after.count == source.count else { continue }
      let diff = after.indices.filter { source[$0] != after[$0] }
      guard diff.count == 1, let i = diff.first,
        [after[i], source[i]].allSatisfy({
          (0x4E00...0x9FFF).contains($0) && !Draft.protected.contains($0)
        })
      else { continue }
      func covers(_ word: String, in text: String) -> Bool {
        let variant = text as NSString
        let range = NSRange(
          location: max(0, i + 1 - word.utf16.count),
          length: min(i + word.utf16.count, source.count) - max(0, i + 1 - word.utf16.count))
        return variant.range(of: word, options: .literal, range: range).location != NSNotFound
      }
      guard terms.contains(where: { covers($0, in: other) }),
        !terms.contains(where: { covers($0, in: first) }),
        let a = String(UnicodeScalar(source[i])!).applyingTransform(.toLatin, reverse: false),
        let b = String(UnicodeScalar(after[i])!).applyingTransform(.toLatin, reverse: false),
        a == b, a.unicodeScalars.contains(where: { CharacterSet.letters.contains($0) }),
        let base = first.applyingTransform(.toLatin, reverse: false),
        let replacement = other.applyingTransform(.toLatin, reverse: false), base == replacement
      else { continue }
      if winner != nil { return first }
      winner = other
    }
    return winner ?? first
  }
}

extension Draft {
  static let protected = Set(
    "不没无别莫非否勿未禁止错零〇一二两三四五六七八九十百千万亿点元块钱日期年月周天时分秒号岁百分之加减正负幺".utf16)

  /// Only an explicit one-Hanzi selection in a segment still on its original first choice.
  /// Extra letters cannot enter pagination, ranking, personal shortcuts or automatic writes.
  func lettersFor(_ selection: NSRange) -> [MouthLetter] {
    guard selection.length == 1, selection.location >= 0,
      selection.location < text.utf16.count
    else { return [] }
    var offset = selection.location
    for part in pieces.indices {
      let piece = pieces[part]
      let current = piece.value(indices[part])!
      if offset >= current.utf16.count {
        offset -= current.utf16.count
        continue
      }
      guard indices[part] == 0, let extras = piece.letters, extras.count <= 144,
        current.unicodeScalars.count <= 49,
        let span = Range(NSRange(location: offset, length: 1), in: current),
        WordBook.accepts(String(current[span])),
        !Self.protected.contains(current[span].utf16.first!)
      else { return [] }
      let at = current[..<span.lowerBound].unicodeScalars.count
      guard at < 48 else { return [] }
      var seen = Set(piece.choices + (piece.more ?? []))
      if let hint = piece.suggestion { seen.insert(hint) }
      var result: [MouthLetter] = []
      for item in extras where item.at == at {
        let c = item.value
        guard c.utf16.count == 1, WordBook.accepts(c), !Self.protected.contains(c.utf16.first!),
          seen.insert(current.replacingCharacters(in: span, with: c)).inserted
        else { continue }
        result.append(item)
        if result.count == 3 { break }
      }
      return result
    }
    return []
  }

  /// A link to one already decoded whole sentence. Never synthesize text from stored words.
  /// The original first choice, suggestion, ranking and accepted text remain unchanged.
  func shortcut(_ terms: [String]) -> WordChoice? {
    guard page == 0, indices[position] == 0, let more = active.more, !more.isEmpty, !terms.isEmpty
    else {
      return nil
    }
    let primary = active.choices + (active.suggestion.map { [$0] } ?? [])
    var index: [[UInt16]: Int] = [:]
    for (priority, word) in terms.prefix(100).enumerated()
    where WordBook.accepts(word) && word.count >= 2
      && !primary.contains(where: { $0.contains(word) })
    {
      let id = Array(word.utf16)
      if index[id] == nil { index[id] = priority }
    }
    if index.isEmpty { return nil }
    let lengths = Set(index.keys.map(\.count))
    let base = Array(primary[0].utf16)
    var best: WordChoice?
    var winner = Int.max
    for (j, sentence) in more.enumerated() {
      let text = Array(sentence.utf16)
      if base.count != text.count { continue }
      let edited = base.indices.filter { base[$0] != text[$0] }
      guard let first = edited.first, let last = edited.last, last - first < 8,
        edited.allSatisfy({ k in
          [base[k], text[k]].allSatisfy {
            (0x4E00...0x9FFF).contains($0) && !Self.protected.contains($0)
          }
        })
      else { continue }
      for size in lengths {
        let lower = max(0, last + 1 - size)
        let upper = min(first, text.count - size)
        if lower > upper { continue }
        for start in lower...upper {
          let bytes = Array(text[start..<(start + size)])
          guard let priority = index[bytes], priority < winner else { continue }
          winner = priority
          let option = Alternative(
            part: position, index: j + 4, sentence: sentence, replacement: nil)
          best = WordChoice(term: terms[priority], option: option)
          if priority == 0 { return best }
        }
      }
    }
    return best
  }
}
