import AppKit

// Original vector mark, drawn for each pixel density. No fonts or downloaded assets.
func render(_ pixels: Int, menu: Bool = false) -> Data {
  let space = CGColorSpace(name: CGColorSpace.sRGB)!
  let c = CGContext(
    data: nil, width: pixels, height: pixels, bitsPerComponent: 8, bytesPerRow: 0,
    space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  let scale = CGFloat(pixels) / 1024
  c.scaleBy(x: scale, y: scale)
  if !menu {
    let r = CGRect(x: 94, y: 94, width: 836, height: 836)
    let s = CGPath(roundedRect: r, cornerWidth: 192, cornerHeight: 192, transform: nil)
    c.saveGState()
    c.setShadow(
      offset: CGSize(width: 0, height: -9), blur: 24, color: CGColor(gray: 0.05, alpha: 0.25))
    c.addPath(s)
    c.fillPath()
    c.restoreGState()
    c.addPath(s)
    c.clip()
    let colors = [
      CGColor(red: 0.0, green: 0.52, blue: 0.48, alpha: 1),
      CGColor(red: 0.02, green: 0.19, blue: 0.22, alpha: 1),
    ]
    c.drawLinearGradient(
      CGGradient(colorsSpace: space, colors: colors as CFArray, locations: [0, 1])!,
      start: CGPoint(x: 310, y: 930), end: CGPoint(x: 760, y: 94), options: [])
  } else {
    c.translateBy(x: -192, y: -192)
    c.scaleBy(x: 1.375, y: 1.375)
  }
  c.setLineCap(.round)
  c.setLineJoin(.round)
  c.setLineWidth(menu ? 63 : 52)
  c.setStrokeColor(menu ? CGColor(gray: 0, alpha: 1) : CGColor(gray: 1, alpha: 0.98))
  c.move(to: CGPoint(x: 210, y: 520))
  c.addCurve(
    to: CGPoint(x: 512, y: 668), control1: CGPoint(x: 398, y: 618),
    control2: CGPoint(x: 401, y: 745))
  c.addCurve(
    to: CGPoint(x: 814, y: 520), control1: CGPoint(x: 623, y: 745),
    control2: CGPoint(x: 626, y: 618))
  c.addCurve(
    to: CGPoint(x: 210, y: 520), control1: CGPoint(x: 682, y: 248),
    control2: CGPoint(x: 342, y: 248))
  c.strokePath()
  if !menu { c.setStrokeColor(CGColor(red: 0.55, green: 1.0, blue: 0.86, alpha: 1)) }
  for i in -1...1 {
    let x = CGFloat(512 + 88 * i)
    let span: CGFloat = i == 0 ? 62 : 24
    c.move(to: CGPoint(x: x, y: 520 - span))
    c.addLine(to: CGPoint(x: x, y: 520 + span))
    c.strokePath()
  }
  return NSBitmapImageRep(cgImage: c.makeImage()!).representation(using: .png, properties: [:])!
}

let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
for pixels in [16, 32, 128, 256, 512] {
  for resolution in [1, 2] {
    let name = "icon_\(pixels)x\(pixels)" + (resolution == 1 ? "" : "@2x") + ".png"
    try render(pixels * resolution).write(
      to: dir.appendingPathComponent("SilentInput.iconset/" + name))
  }
}
try render(18, menu: true).write(to: dir.appendingPathComponent("Menu.png"))
try render(36, menu: true).write(to: dir.appendingPathComponent("Menu@2x.png"))
