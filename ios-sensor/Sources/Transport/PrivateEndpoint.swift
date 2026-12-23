import Foundation

/// No DNS or redirects. Only canonical RFC 1918 IPv4 literals.
enum PrivateEndpoint {
    static func parse(_ input: String) -> URL? {
        var address = input.trimmingCharacters(in: .whitespacesAndNewlines)
        if address.hasPrefix("ws://") { address.removeFirst(5) }
        if address.hasSuffix("/") { address.removeLast() }
        let parts = address.split(separator: ":", omittingEmptySubsequences: false)
        guard (1...2).contains(parts.count) else { return nil }
        let octets = parts[0].split(separator: ".", omittingEmptySubsequences: false)
        guard octets.count == 4 else { return nil }
        let ip = octets.compactMap { UInt8($0) }
        guard ip.count == 4, ip.map(String.init).joined(separator: ".") == parts[0] else { return nil }
        guard ip[0] == 10 || (ip[0] == 172 && (16...31).contains(ip[1]))
            || (ip[0] == 192 && ip[1] == 168) else { return nil }
        let port = parts.count == 2 ? parts[1] : "8765"
        guard let p = UInt16(port), p > 0, String(p) == port else { return nil }
        return URL(string: "ws://\(parts[0]):\(p)/")
    }

    static func validPIN(_ text: String) -> Bool {
        text.utf8.count == 6 && text.utf8.allSatisfy { (48...57).contains($0) }
    }
}

final class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}
