import AppKit

/// A short trace of the actual normalized optical/mesh movement. No microphone,
/// fabricated idle waveform or frame history. Missing observations fade to rest.
struct MouthTrace {
  static let count = 17
  private var samples: [(time: TimeInterval, value: CGFloat)] = []
  private var lastMovement: TimeInterval?
  mutating func push(_ level: Int, at time: TimeInterval) {
    guard (0...100).contains(level), time.isFinite, time >= (samples.last?.time ?? time) else {
      return
    }
    samples.removeAll { time - $0.time > 1 }
    if samples.count >= 32 { samples.removeFirst() }
    samples.append((time, CGFloat(level) / 100))
    if level > 0 { lastMovement = time }
  }

  func moving(at now: TimeInterval) -> Bool {
    guard let lastMovement, let last = samples.last else { return false }
    return now >= last.time && now - lastMovement < 0.84 && now - last.time < 0.44
  }

  func heights(at now: TimeInterval) -> [CGFloat] {
    let still = Array(repeating: CGFloat.zero, count: Self.count)
    guard moving(at: now), let last = samples.last else { return still }
    let gain = CGFloat(min(1, max(0, (0.44 - (now - last.time)) / 0.26)))
    return (0..<Self.count).map { index in
      let stamp = now - Double(Self.count - 1 - index) * 0.044
      guard let left = samples.last(where: { $0.time <= stamp }) else { return 0 }
      let age = stamp - left.time
      guard age <= 0.22 else { return 0 }
      guard let right = samples.first(where: { $0.time > stamp }) else { return gain * left.value }
      let alpha = CGFloat(age / (right.time - left.time))
      return gain * (left.value * (1 - alpha) + right.value * alpha)
    }
  }
}

private final class CapsuleView: NSView {
  var heights: [CGFloat] = []
  let live: Bool
  init(size: NSSize, live: Bool) {
    self.live = live
    super.init(frame: NSRect(origin: .zero, size: size))
  }
  required init?(coder: NSCoder) { nil }
  override var isFlipped: Bool { true }

  override func draw(_ dirtyRect: NSRect) {
    let r = bounds.insetBy(dx: 0.5, dy: 0.5)
    let shape = NSBezierPath(roundedRect: r, xRadius: r.midY, yRadius: r.midY)
    NSColor(srgbRed: 0.042, green: 0.047, blue: 0.058, alpha: 0.97).setFill()
    shape.fill()
    NSColor(white: 1, alpha: 0.17).setStroke()
    shape.lineWidth = 0.75
    shape.stroke()
    let mint = NSColor(srgbRed: 0.40, green: 0.96, blue: 0.81, alpha: 1)
    guard live else {
      mint.setFill()
      NSBezierPath(ovalIn: NSRect(x: 17, y: r.midY - 3.5, width: 7, height: 7)).fill()
      return
    }
    for (i, value) in heights.enumerated() {
      let inset = CGFloat(min(i, heights.count - 1 - i))
      let edge = min(1, 0.55 + inset * 0.15)
      let h = 3 + 24 * value * edge
      mint.withAlphaComponent(0.6 + min(0.4, value + inset * 0.05)).setFill()
      let bar = NSRect(x: 17 + CGFloat(i) * 4, y: bounds.midY - h / 2, width: 2.6, height: h)
      NSBezierPath(roundedRect: bar, xRadius: 1.3, yRadius: 1.3).fill()
    }
  }
}

/// This panel does not take focus, accept clicks, or obscure the insertion point.
final class Palette {
  let window: NSPanel
  private var revision = 0
  private var timer: Timer?
  private var trace = MouthTrace()
  private let now: () -> TimeInterval

  init(now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }) {
    self.now = now
    window = NSPanel(
      contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
      backing: .buffered, defer: false)
    window.level = .popUpMenu
    window.isFloatingPanel = true
    window.hidesOnDeactivate = false
    window.collectionBehavior = [
      .canJoinAllSpaces, .fullScreenAuxiliary, .transient, .ignoresCycle,
    ]
    window.isOpaque = false
    window.backgroundColor = .clear
    window.hasShadow = true
    window.ignoresMouseEvents = true
    window.isRestorable = false
    window.isReleasedWhenClosed = false
  }
  func recording(_ shortcut: Shortcut, at caret: NSRect?) {
    let key = shortcut.modifierTap ? "右 Option" : shortcut.label
    show("无声输入中", "\(key) 停止", at: caret, live: true)
  }

  private func resetMeter() {
    timer?.invalidate()
    timer = nil
    trace = MouthTrace()
  }

  private func drawTrace() {
    guard let canvas = window.contentView as? CapsuleView, canvas.live else {
      resetMeter()
      return
    }
    let time = now()
    canvas.heights = trace.heights(at: time)
    if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
      // A stationary level for reduced motion, with no moving history.
      canvas.heights = Array(repeating: canvas.heights.last ?? 0, count: MouthTrace.count)
    }
    canvas.needsDisplay = true
    if !trace.moving(at: time) { resetMeter() }
  }

  func motion(_ level: Int) {
    guard (window.contentView as? CapsuleView)?.live == true, (0...100).contains(level) else {
      return
    }
    trace.push(level, at: now())
    drawTrace()
    guard timer == nil, trace.moving(at: now()) else { return }
    let next = Timer(timeInterval: 1.0 / 24, repeats: true) { [weak self] timer in
      guard let self else {
        timer.invalidate()
        return
      }
      self.drawTrace()
    }
    timer = next
    RunLoop.main.add(next, forMode: .common)
  }

  func show(
    _ title: String, _ detail: String, at caret: NSRect?, expires: TimeInterval? = nil,
    live: Bool = false
  ) {
    revision &+= 1
    resetMeter()
    let text = Look.label(title, 14, .medium, .white)
    let hint = Look.label(detail, 12, .regular, NSColor(white: 0.78, alpha: 1))
    let start: CGFloat = live ? 96 : 32
    let primary = min(360, ceil(text.intrinsicContentSize.width) + 9)
    let secondary = detail.isEmpty ? 0 : min(225, ceil(hint.intrinsicContentSize.width) + 26)
    let size = NSSize(width: start + primary + secondary + 12, height: live ? 46 : 42)
    let canvas = CapsuleView(size: size, live: live)
    if live { canvas.heights = trace.heights(at: now()) }
    canvas.put(text, start, floor((size.height - 20) / 2), primary, 20)
    if secondary > 0 {
      let left = start + primary
      let rule = NSView()
      rule.wantsLayer = true
      rule.layer?.backgroundColor = NSColor(white: 1, alpha: 0.24).cgColor
      canvas.put(rule, left + 4, (size.height - 14) / 2, 0.5, 14)
      canvas.put(hint, left + 15, floor((size.height - 18) / 2), secondary - 15, 18)
    }
    let anchor = caret.flatMap { rect -> NSRect? in
      guard rect.height > 0, rect.origin.x.isFinite, rect.origin.y.isFinite,
        Look.panelScreens.contains(where: { $0.frame.contains(rect.origin) })
      else { return nil }
      return rect
    }
    let bounds =
      Look.screen(for: anchor?.origin ?? Look.fallbackPoint)?.visibleFrame
      ?? NSRect(x: 0, y: 0, width: 1024, height: 768)
    var frame = NSRect(
      origin: NSPoint(x: floor(bounds.midX - size.width / 2), y: bounds.minY + 48), size: size)
    if let anchor, frame.insetBy(dx: -8, dy: -10).intersects(anchor.insetBy(dx: -1, dy: 0)) {
      frame.origin.y = min(anchor.maxY + 16, bounds.maxY - size.height - 4)
    }
    window.setFrame(frame, display: false)
    window.contentView = canvas
    window.invalidateShadow()
    #if !VERIFICATION
      guard Look.mayPresent(window.frame) else {
        hide()
        return
      }
      window.orderFrontRegardless()
    #endif
    if let expires {
      let current = revision
      DispatchQueue.main.asyncAfter(deadline: .now() + expires) { [weak self] in
        if self?.revision == current { self?.hide() }
      }
    }
  }

  func hide() {
    revision &+= 1
    resetMeter()
    window.orderOut(nil)
    window.contentView = nil
  }
  deinit { timer?.invalidate() }
}
