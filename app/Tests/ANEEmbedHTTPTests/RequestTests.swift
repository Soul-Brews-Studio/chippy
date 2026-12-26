import XCTest
@testable import ANEEmbedHTTP

/// What reaches a port is anybody's: no bytes may end the app.
final class RequestTests: XCTestCase {
    private func request(_ head: String, _ body: String = "") -> HTTPRequest? { HTTPRequest(Data((head.replacingOccurrences(of: "\n", with: "\r\n") + "\r\n\r\n" + body).utf8)) }

    func testALengthThatIsNone() {
        for length in ["-1", "-9223372036854775808", "abc", "", "1e3"] {
            let r = request("GET /health HTTP/1.1\nContent-Length: \(length)", "ab")
            XCTAssertEqual(r?.path, "/health", length)
            XCTAssertEqual(r?.body.count, 0, length)
        }
        XCTAssertNil(request("POST /api/embed HTTP/1.1\nContent-Length: 9223372036854775807", "ab"))      // it waits for the rest, and `receive` has a limit
        XCTAssertEqual(request("POST /api/embed?a=b%20c HTTP/1.1\nContent-Length: 2", "abc").map { "\($0.method) \($0.query) \(String(decoding: $0.body, as: UTF8.self))" }, #"POST ["a": "b c"] ab"#)
    }

    /// A page that is open in a browser here reaches this port too. Its browser tells on it, or the name does.
    func testAWebPageIsNobodyHere() {
        for (head, page) in [("Host: 127.0.0.1:11435", false), ("Host: localhost", false), ("Host: [::1]:11435", false), ("Accept: */*", false),
                             ("Host: 127.0.0.1:11435\nOrigin: https://page.example", true), ("Host: 127.0.0.1:11435\nOrigin: null", true), ("Host: page.example:11435", true), ("Host: 127.0.0.1.page.example", true)] {
            XCTAssertEqual(request("POST /api/workers HTTP/1.1\n" + head)?.isFromAPage, page, head)
        }
    }
}
