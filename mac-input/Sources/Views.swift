import AppKit
import CoreImage

final class Canvas: NSView {
  override var isFlipped: Bool { true }
}

enum Look {
  static let mint = NSColor(name: nil) { appearance in
    let dark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
    return dark
      ? NSColor(srgbRed: 0.26, green: 0.89, blue: 0.76, alpha: 1)
      : NSColor(srgbRed: 0.0, green: 0.40, blue: 0.36, alpha: 1)
  }
  static func label(
    _ text: String, _ size: CGFloat = 13, _ weight: NSFont.Weight = .regular,
    _ color: NSColor = .labelColor
  ) -> NSTextField {
    let label = NSTextField(labelWithString: text)
    label.font = .systemFont(ofSize: size, weight: weight)
    label.textColor = color
    label.lineBreakMode = .byTruncatingTail
    return label
  }

  static func candidate(_ draft: Draft, _ row: Int, _ book: WordBook) -> String? {
    if row == 4 { return draft.shortcut(book.terms)?.label }
    guard let index = draft.itemIndex(row), let text = draft.active.value(index) else { return nil }
    let familiar = book.matched(text) != nil
    return (index == 3 ? "复核建议  " : "") + (familiar ? "★ " : "") + text
  }

  // A process-local display restriction for running on a laptop during presentations.
  // No display changes, saved screen identifiers or global defaults.
  static let internalOnly = ProcessInfo.processInfo.environment["SILENTINPUT_DISPLAY"] == "internal"
  static var panelScreens: [NSScreen] {
    guard internalOnly else { return NSScreen.screens }
    return NSScreen.screens.filter { screen in
      guard
        let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber
      else { return false }
      let id = number.uint32Value
      return CGDisplayIsBuiltin(id) != 0 && CGDisplayIsInMirrorSet(id) == 0
    }
  }

  static func mayPresent(_ rect: NSRect) -> Bool {
    !internalOnly || panelScreens.contains { $0.frame.contains(rect) }
  }

  static var fallbackPoint: NSPoint {
    let point = NSEvent.mouseLocation
    guard internalOnly, let builtIn = panelScreens.first, !builtIn.frame.contains(point) else {
      return point
    }
    return NSPoint(x: builtIn.visibleFrame.midX, y: builtIn.visibleFrame.midY)
  }

  static func center(_ window: NSWindow) {
    guard let screen = screen(for: fallbackPoint) else { return }
    let rect = screen.visibleFrame
    window.setFrameOrigin(
      NSPoint(x: rect.midX - window.frame.width / 2, y: rect.midY - window.frame.height / 2 + 18))
  }
  static func screen(for point: NSPoint) -> NSScreen? {
    let screens = panelScreens
    return screens.first(where: { $0.frame.contains(point) })
      ?? (internalOnly ? screens.first : NSScreen.main)
  }
}

extension NSView {
  @discardableResult func put<T: NSView>(
    _ item: T, _ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat
  ) -> T {
    item.frame = NSRect(x: x, y: y, width: w, height: h)
    addSubview(item)
    return item
  }
}

final class PairingPanel: NSObject, NSWindowDelegate {
  let window: NSPanel
  let picture = NSImageView()
  let title = Look.label("", 17, .semibold)
  let note = Look.label("", 13, .regular, .secondaryLabelColor)
  let spinner = NSProgressIndicator()
  var onClose: (() -> Void)?

  override init() {
    window = NSPanel(
      contentRect: NSRect(x: 0, y: 0, width: 384, height: 398),
      styleMask: [.titled, .closable, .nonactivatingPanel], backing: .buffered, defer: false)
    super.init()
    window.title = "SilentInput  ·  连接 iPhone"
    window.isReleasedWhenClosed = false
    window.delegate = self
    window.hidesOnDeactivate = false
    window.level = .floating
    window.isRestorable = false
    let view = Canvas(frame: window.contentView!.bounds)
    window.contentView = view
    title.alignment = .center
    note.alignment = .center
    note.maximumNumberOfLines = 2
    note.lineBreakMode = .byWordWrapping
    view.put(title, 16, 20, 352, 28)
    view.put(note, 16, 54, 352, 46)
    view.put(picture, 70, 103, 244, 244)
    spinner.style = .spinning
    spinner.isDisplayedWhenStopped = false
    view.put(spinner, 176, 204, 32, 32)
    let local = Look.label("仅限可信私网    ·    麦克风关闭    ·    不存录像", 12, .regular, Look.mint)
    local.alignment = .center
    view.put(local, 16, 361, 352, 20)
  }

  static func qr(_ value: String) -> NSImage? {
    guard let filter = CIFilter(name: "CIQRCodeGenerator") else { return nil }
    filter.setValue(Data(value.utf8), forKey: "inputMessage")
    filter.setValue("M", forKey: "inputCorrectionLevel")
    guard let source = filter.outputImage else { return nil }
    let scale: CGFloat = 12
    let margin = 4 * scale
    let transformed = source.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
    let bounds = transformed.extent.insetBy(dx: -margin, dy: -margin)
    let full = transformed.composited(over: CIImage(color: .white).cropped(to: bounds))
    guard let cg = CIContext().createCGImage(full, from: bounds) else { return nil }
    return NSImage(cgImage: cg, size: NSSize(width: 244, height: 244))
  }

  func update(_ hub: Hub) {
    guard hub.link == .pairing || hub.link == .loading else {
      window.orderOut(nil)
      picture.image = nil
      spinner.stopAnimation(nil)
      return
    }
    if let ticket = hub.ticket {
      spinner.stopAnimation(nil)
      title.stringValue = "用 SilentSensor 扫码"
      note.stringValue =
        hub.isArmed
        ? "打开手机上的 SilentSensor 扫码并开启预览。\n保持光标不动，连接后本次输入会自动开始。"
        : "手机和 Mac 连入同一 Wi-Fi，在手机上选择\n「扫码连接 Mac」，确认后开启预览。"
      if picture.image == nil { picture.image = Self.qr(ticket) }
    } else {
      title.stringValue = "正在加载本机模型"
      note.stringValue = "只需连接一次，保持手机上的相机预览开启。"
      picture.image = nil
      spinner.startAnimation(nil)
    }
    if !window.isVisible {
      Look.center(window)
      if Look.mayPresent(window.frame) { window.orderFrontRegardless() }
    }
  }
  func windowWillClose(_ notification: Notification) { onClose?() }
}
