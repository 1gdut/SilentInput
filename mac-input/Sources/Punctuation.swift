import Foundation

extension Draft {
  /// Choose complete visual candidates (including the local vocabulary tie-break) first.
  /// If *any* segment has unusable markup, use the ordinary piece endings for all of them.
  func directText(words: [String]) -> String {
    let values = pieces.map { $0.preferred(words) }
    guard let last = pieces.last?.marks?.last, "。？".contains(last) else {
      return values.joined()
    }
    var output = ""
    for (piece, value) in zip(pieces, values) {
      guard let marks = piece.marks, let end = value.last, "。？，".contains(end),
        piece.suggestion == nil, piece.more == nil, piece.letters == nil,
        (1...64).contains(marks.utf16.count), marks.count == marks.utf16.count,
        value.utf16.count == marks.count + 1, piece.choices[0].utf16.count == value.utf16.count,
        value.dropLast().unicodeScalars.allSatisfy({ (0x4e00...0x9fff).contains($0.value) }),
        marks.allSatisfy({ "_，。？、".contains($0) })
      else { return values.joined() }
      for (character, mark) in zip(value.dropLast(), marks) {
        output.append(character)
        if mark != "_" { output.append(mark) }
      }
    }
    return output
  }
}
