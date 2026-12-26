import XCTest
@testable import ANEEmbedCore

final class StatsTests: XCTestCase {
    func testTheSpeedOfLongCallsDoesNotJump() {
        let s = Stats()
        s.record(texts: 32, tokens: 0, slots: 0, seconds: 0.1)
        XCTAssertEqual(s.snapshot(window: 2).textsPerSecond, 16)           // short ones: the mean over the window that was asked for
        s.record(texts: 32, tokens: 0, slots: 0, seconds: 4)
        XCTAssertEqual(s.snapshot(window: 2).textsPerSecond, 8)            // two such calls take 8 s
        s.record(texts: 32, tokens: 0, slots: 0, seconds: 60)
        XCTAssertEqual(s.snapshot(window: 2).textsPerSecond, 9.6)          // 10 s at most
        XCTAssertEqual(s.snapshot(window: 5).lastRequests.map(\.id), [3, 2, 1])
    }
}
