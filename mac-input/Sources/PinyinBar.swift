import AppKit

protocol PinyinPresentation {
  var display: String { get }
  var displayCaret: Int { get }
  var visible: [HanziChoice] { get }
  var selected: Int { get }
  var offset: Int { get }
  var hasMore: Bool { get }
}

extension PinyinBuffer: PinyinPresentation {
  var displayCaret: Int { prefix.count + cursor }
}

/// IMK uses desktop coordinates (including negative origins on secondary displays).
/// Test the actual display bounds. Look.screen intentionally falls back to the main
/// screen and cannot distinguish a missing caret from a real one.
enum CandidatePlacement {
  static func reliable(_ r: NSRect, in screens: [NSRect]) -> Bool {
    guard r.origin != .zero,
      [r.origin.x, r.origin.y, r.size.width, r.size.height].allSatisfy({ $0.isFinite }),
      r.size.width >= 0, r.size.height > 0
    else { return false }
    return screens.contains { screen in
      r.size.width <= screen.width && r.size.height <= screen.height
        && screen.contains(NSPoint(x: r.minX, y: r.midY))
    }
  }

  static func anchor(line: NSRect?, fallback: () -> NSRect?, screens: [NSRect]) -> NSRect? {
    if let line, reliable(line, in: screens) { return line }
    if let other = fallback(), reliable(other, in: screens) { return other }
    return nil
  }

  static func frame(size: NSSize, caret r: NSRect, in region: NSRect) -> NSRect {
    let width = min(size.width, region.width - 10)
    let h = size.height
    let left = min(max(region.minX + 4, r.minX - 4), region.maxX - width - 4)
    let below = r.minY - 5 - h
    let bottom = min(
      region.maxY - h - 5,
      max(region.minY + 4, below < region.minY + 4 ? r.maxY + 5 : below))
    return NSRect(x: left, y: bottom, width: width, height: h)
  }
}

private final class SuggestionPanel: NSPanel {
  override var canBecomeKey: Bool { false }
  override var canBecomeMain: Bool { false }
}
private final class ChoiceButton: NSButton {
  override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// A non-activating strip next to the caret. It contains only the keys currently
/// composing and local candidates. Nothing from the client's document is copied.
final class PinyinBar: NSObject {
  private let window = SuggestionPanel(
    contentRect: .zero,
    styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
  private var choose: ((Int) -> Void)?
  private var lastCaret: NSRect?
  private var fallbackPoint: NSPoint?

  private func reference(_ caret: NSRect?) -> (NSRect, NSRect) {
    let displays = Look.panelScreens
    let frames = displays.map(\.visibleFrame)
    lastCaret = CandidatePlacement.anchor(line: caret, fallback: { lastCaret }, screens: frames)
    if fallbackPoint == nil { fallbackPoint = Look.fallbackPoint }
    let r = lastCaret ?? NSRect(origin: fallbackPoint!, size: .zero)
    let region =
      frames.first { $0.contains(NSPoint(x: r.minX, y: r.midY)) }
      ?? Look.screen(for: r.origin)?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1024, height: 768)
    return (r, region)
  }

  func reposition(at caret: NSRect?) {
    guard let view = window.contentView, choose != nil, let caret else { return }
    let (r, region) = reference(caret)
    let frame = CandidatePlacement.frame(size: view.frame.size, caret: r, in: region)
    guard Look.mayPresent(frame) else {
      hide()
      return
    }
    if frame != window.frame { window.setFrame(frame, display: false) }
  }
  override init() {
    super.init()
    window.level = .popUpMenu
    window.isOpaque = false
    window.hasShadow = true
    window.backgroundColor = .clear
    window.hidesOnDeactivate = false
    window.isRestorable = false
    window.isReleasedWhenClosed = false
    window.collectionBehavior = [
      .canJoinAllSpaces, .fullScreenAuxiliary, .transient, .ignoresCycle,
    ]
  }
  @objc private func pick(_ sender: NSButton) { choose?(sender.tag) }

  func show(
    _ buffer: PinyinPresentation, raw: Bool, at caret: NSRect?, choose: @escaping (Int) -> Void
  ) {
    self.choose = choose
    let (r, region) = reference(caret)
    let h: CGFloat = raw ? 72 : 44
    let top: CGFloat = raw ? 34 : 6
    let canvas = Canvas()
    canvas.wantsLayer = true
    canvas.layer?.cornerRadius = 11
    canvas.layer?.masksToBounds = true
    canvas.layer?.backgroundColor = NSColor.windowBackgroundColor.cgColor
    canvas.layer?.borderWidth = 0.5
    canvas.layer?.borderColor = NSColor.separatorColor.cgColor
    let maxItem = min(160, floor((region.width - 86) / CGFloat(PinyinBuffer.pageSize)))
    var x: CGFloat = 6
    for (i, item) in buffer.visible.enumerated() {
      let selected = i == buffer.selected
      let pick = ChoiceButton(title: "", target: self, action: #selector(self.pick(_:)))
      pick.tag = i
      pick.isBordered = false
      pick.focusRingType = .none
      pick.bezelStyle = .regularSquare
      pick.wantsLayer = true
      pick.layer?.cornerRadius = 7
      let color = selected ? NSColor.white : NSColor.labelColor
      if selected {
        pick.layer?.backgroundColor =
          NSColor(srgbRed: 0.00, green: 0.38, blue: 0.33, alpha: 1).cgColor
      }
      let value = NSMutableAttributedString(
        string: "\(i+1)  ",
        attributes: [
          .foregroundColor: selected
            ? NSColor.white.withAlphaComponent(0.83) : NSColor.secondaryLabelColor,
          .font: NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .medium),
        ])
      value.append(
        NSAttributedString(
          string: item.text,
          attributes: [
            .foregroundColor: color, .font: NSFont.systemFont(ofSize: 16, weight: .medium),
          ]))
      pick.attributedTitle = value
      pick.lineBreakMode = .byTruncatingTail
      pick.setAccessibilityLabel("\(i+1) \(item.text)")
      let width = min(maxItem, ceil(value.size().width) + 21)
      canvas.put(pick, x, top, width, 32)
      x += width + 2
    }
    if buffer.visible.isEmpty {
      canvas.put(Look.label("回车输入字母", 13, .regular, .secondaryLabelColor), 13, top + 5, 114, 21)
      x = 135
    }
    if buffer.offset > 0 || buffer.hasMore {
      for (tag, glyph) in [(-1, "chevron.left"), (-2, "chevron.right")] {
        let btn = ChoiceButton(
          image: NSImage(
            systemSymbolName: glyph, accessibilityDescription: tag == -1 ? "上一页" : "下一页")!,
          target: self, action: #selector(pick(_:)))
        btn.isBordered = false
        btn.tag = tag
        btn.isEnabled = tag == -1 ? buffer.offset > 0 : buffer.hasMore
        btn.contentTintColor = .secondaryLabelColor
        canvas.put(btn, x, top + 2, 22, 28)
        x += 22
      }
    }
    let width = min(region.width - 10, max(raw ? 176 : 96, x + 6))
    if raw {
      let display = buffer.display
      let position = display.index(
        display.startIndex, offsetBy: buffer.displayCaret)
      let text = Look.label(
        String(display[..<position]) + "▏" + String(display[position...]), 15, .medium)
      text.lineBreakMode = .byTruncatingHead
      canvas.put(text, 14, 7, width - 26, 22)
      let rule = NSBox()
      rule.boxType = .separator
      canvas.put(rule, 12, 31, width - 24, 1)
    }
    canvas.frame = NSRect(x: 0, y: 0, width: width, height: h)
    window.setFrame(
      CandidatePlacement.frame(size: canvas.frame.size, caret: r, in: region), display: false)
    window.contentView = canvas
    window.invalidateShadow()
    #if !VERIFICATION
      guard Look.mayPresent(window.frame) else {
        hide()
        return
      }
      window.orderFrontRegardless()
    #endif
  }
  func hide() {
    window.orderOut(nil)
    window.contentView = nil
    choose = nil
    lastCaret = nil
    fallbackPoint = nil
  }
  #if VERIFICATION
    var rendered: NSView? { window.contentView }
    var currentCaret: NSRect? { lastCaret }
    var panelFrame: NSRect { window.frame }
  #endif
}
