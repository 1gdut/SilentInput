import AppKit
import Carbon

let key = "org.silentinput.inputmethod.Research"
let user = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
let installed = user.appendingPathComponent("Input Methods/SilentInputLab.app", isDirectory: true)

func entries() -> [TISInputSource] {
  let filter = [kTISPropertyBundleID as String: key] as CFDictionary
  guard let entries = TISCreateInputSourceList(filter, true) else { return [] }
  return entries.takeRetainedValue() as? [TISInputSource] ?? []
}
func property(_ source: TISInputSource, _ key: CFString) -> AnyObject? {
  guard let value = TISGetInputSourceProperty(source, key) else { return nil }
  return Unmanaged<AnyObject>.fromOpaque(value).takeUnretainedValue()
}
let register = CommandLine.arguments.dropFirst().first == "--register"
let update = CommandLine.arguments.dropFirst().first == "--check-stopped"
if update {
  guard NSRunningApplication.runningApplications(withBundleIdentifier: key).isEmpty,
    !entries().contains(where: { property($0, kTISPropertyInputSourceIsSelected) as? Bool == true })
  else {
    print(
      "Switch away from SilentInput and quit it before updating. No keyboard changes were made.")
    exit(3)
  }
  exit(0)
}
if register {
  guard Bundle(url: installed)?.bundleIdentifier == key else {
    print("No matching bundle in this user's Input Methods directory")
    exit(1)
  }
  let result = TISRegisterInputSource(installed as CFURL)
  print("TIS register result \(result)")
  if result != noErr { exit(1) }
  NSUpdateDynamicServices()
}
let sources = entries()
print("SilentInput sources: \(sources.count)")
for source in sources {
  let name = property(source, kTISPropertyInputSourceID) as? String ?? ""
  let enabled = property(source, kTISPropertyInputSourceIsEnabled) as? Bool ?? false
  let selected = property(source, kTISPropertyInputSourceIsSelected) as? Bool ?? false
  let type = property(source, kTISPropertyInputSourceType) as? String ?? ""
  let languages = property(source, kTISPropertyInputSourceLanguages) as? [String] ?? []
  print("\(name) \(type) \(languages) enabled=\(enabled) selected=\(selected)")
}
if register && sources.isEmpty { exit(2) }
