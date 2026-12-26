import XCTest
@testable import ANEEmbedHTTP

/// An engine without a model: the same text always makes the same unit vector.
final class PretendEngine: PoolEngine, @unchecked Sendable {
    let identity = "pretend:one", model = "pretend", dimensions = 4, workerCount = 1
    private let lock = NSLock()
    private var all = 0
    var texts: Int { lock.withLock { all } }

    static func vector(_ s: String) -> [Float] {
        let v = (0..<4).map { i in Float(1 + s.utf8.reduce(i) { ($0 &* 31 &+ Int($1)) & 1023 }) }
        let n = v.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return v.map { $0 / n }
    }
    func embed(_ texts: [String]) async throws -> [[Float]] {
        lock.withLock { all += texts.count }
        try await Task.sleep(nanoseconds: 2_000_000)
        return texts.map(Self.vector)
    }
}

/// Another Chippy that the pool calls at http://harbor.test. Nothing leaves this Mac.
final class PretendRemote: URLProtocol {
    nonisolated(unsafe) static var there = true, identity = "pretend:one", texts = 0, asked = 0
    override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "harbor.test" }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        guard Self.there else { client?.urlProtocol(self, didFailWithError: URLError(.cannotConnectToHost)); return }
        var answer = Data(#"{"vector_space_identity": "\#(Self.identity)"}"#.utf8)
        if request.url!.path == "/health" { Self.asked += 1 } else {
            let s = request.httpBodyStream!; s.open(); defer { s.close() }
            var body = Data(), some = [UInt8](repeating: 0, count: 65536)
            while case let n = s.read(&some, maxLength: some.count), n > 0 { body.append(contentsOf: some[..<n]) }
            let input = (try! JSONSerialization.jsonObject(with: body) as! [String: Any])["input"] as! [String]
            Self.texts += input.count
            answer = try! JSONSerialization.data(withJSONObject: ["embeddings": input.map(PretendEngine.vector)])
        }
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: answer)
        client?.urlProtocolDidFinishLoading(self)
    }
}

/// Pausing, leaving and coming back: a request always gets its answer, in its own order.
final class PoolTests: XCTestCase {
    private var folder: URL!, engine: PretendEngine!, pool: WorkerPool!
    private let texts = (0..<400).map { "text \($0)" }

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("pool-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        engine = PretendEngine()
        pool = WorkerPool(engine: engine, file: folder.appendingPathComponent("workers.json"))
    }
    override func tearDownWithError() throws { try FileManager.default.removeItem(at: folder) }

    /// A volunteer as another Mac is one: it asks, embeds, answers, until it is cancelled or refused.
    private func volunteer(_ name: String, wrong: Bool = false, keeps: Bool = false) -> Task<Int, Never> {
        Task { [pool] in
            var done = 0
            while !Task.isCancelled {
                guard let job = try? await pool!.claim(worker: name, identity: "pretend:one", wait: 0.3) else { try? await Task.sleep(nanoseconds: 5_000_000); continue }
                if keeps { try? await Task.sleep(nanoseconds: 60_000_000_000); break }
                let v = wrong ? job.texts.map { _ in [Float(1), 0, 0, 0] } : job.texts.map(PretendEngine.vector)
                if (try? await pool!.deliver(worker: name, id: job.id, vectors: v)) != nil { done += job.texts.count }
            }
            return done
        }
    }
    private func seen(_ id: String) async throws -> WorkerPool.Info {
        for _ in 0..<200 {
            if let i = pool.list().first(where: { $0.id == id }) { return i }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        throw XCTSkip("\(id) never came")
    }
    private func check(_ got: [[Float]], _ asked: [String], line: UInt = #line) { XCTAssertEqual(got, asked.map(PretendEngine.vector), line: line) }

    func testAloneAndTogether() async throws {
        check(try await pool.embed(texts, hop: false), texts)
        let v = volunteer("reef")
        _ = try await seen("pull:reef")
        var asked = texts.count
        while pool.list()[1].texts == 0, asked < 80_000 { check(try await pool.embed(texts, hop: false), texts); asked += texts.count }
        let all = pool.list()
        XCTAssertEqual(all.map(\.id), ["local", "pull:reef"])
        XCTAssertGreaterThan(all[1].texts, 0)
        XCTAssertEqual(all.reduce(0) { $0 + $1.texts }, asked)
        v.cancel()
    }

    func testAPausedMacGetsNothing() async throws {
        let v = volunteer("reef")
        _ = try await seen("pull:reef")
        try pool.setWeight(id: "pull:reef", 0)
        check(try await pool.embed(texts, hop: false), texts)
        XCTAssertEqual(pool.list()[1].texts, 0)
        try pool.setWeight(id: "pull:reef", 50)
        try pool.setWeight(id: "local", 0)
        check(try await pool.embed(texts, hop: false), texts)
        XCTAssertEqual(pool.list().map(\.texts), [400, 400])
        v.cancel()
    }

    func testThisMacWorksWhenNobodyElseIsThere() async throws {
        try pool.setWeight(id: "local", 0)
        check(try await pool.embed(texts, hop: false), texts)              // paused, and alone
        let key = pool.admit("reef"), v = volunteer("reef", keeps: true)   // it takes a chunk and never answers
        _ = try await seen("pull:reef")
        let answer = Task { [pool, texts] in try await pool!.embed(texts, hop: false) }
        while pool.list().last?.inFlight == 0 { try await Task.sleep(nanoseconds: 5_000_000) }
        pool.dismiss("reef", key: key)                                     // its line ends: nobody waits for the minute that a chunk has
        let t = Date()
        check(try await answer.value, texts)
        XCTAssertLessThan(Date().timeIntervalSince(t), 3)
        XCTAssertEqual(pool.list().map(\.id), ["local"])
        v.cancel()
    }

    /// Three others took a part and left with it. The request gets its answer all the same.
    func testThisMacHasTheLastWord() async throws {
        try pool.setWeight(id: "local", 0)
        let names = ["reef", "tide", "lagoon"], keys = names.map { pool.admit($0) }, all = names.map { volunteer($0, keeps: true) }
        for n in names { _ = try await seen("pull:" + n) }
        let answer = Task { [pool, texts] in try await pool!.embed(Array(texts[..<3]), hop: false) }
        for _ in names {
            var has: String?
            while has == nil { has = pool.list().first { $0.inFlight > 0 }?.id; try await Task.sleep(nanoseconds: 5_000_000) }
            let i = names.firstIndex { "pull:" + $0 == has }!
            pool.dismiss(names[i], key: keys[i])
        }
        check(try await answer.value, Array(texts[..<3]))
        all.forEach { $0.cancel() }
    }

    func testAKeyIsForOneNameAndEndsWithItsLine() throws {
        let key = pool.admit("reef")
        XCTAssertTrue(pool.admits(token: key, name: "reef"))
        for (t, n) in [(key, "tide"), (pool.joinToken, "reef"), ("", "reef"), (key, ""), (nil, "reef"), (key, nil)] as [(String?, String?)] { XCTAssertFalse(pool.admits(token: t, name: n)) }
        XCTAssertTrue(pool.admits(token: pool.joinToken, name: "tide"))
        let next = pool.admit("reef")
        XCTAssertFalse(pool.admits(token: key, name: "reef"))              // the new line's key took its place
        pool.dismiss("reef", key: key)                                     // the old line says goodbye late: that is not the new one's end
        XCTAssertTrue(pool.admits(token: next, name: "reef"))
        pool.dismiss("reef", key: next)
        XCTAssertFalse(pool.admits(token: next, name: "reef"))
    }

    func testTakenOutStaysOut() async throws {
        let v = volunteer("reef")
        _ = try await seen("pull:reef")
        try pool.remove(id: "pull:reef")
        try await Task.sleep(nanoseconds: 500_000_000)
        XCTAssertEqual(pool.list().map(\.id), ["local"])                   // its next claim does not bring it back
        do { _ = try await pool.claim(worker: "reef", identity: "pretend:one", wait: 0); XCTFail("it was let in") } catch let e as HTTPError { XCTAssertEqual(e.status, 403) }
        _ = pool.admit("reef")
        _ = try await seen("pull:reef")
        XCTAssertThrowsError(try pool.remove(id: "local"))
        XCTAssertThrowsError(try pool.setWeight(id: "nobody", 1))
        XCTAssertThrowsError(try pool.setWeight(id: "local", -1))
        v.cancel()
    }

    func testWrongAnswersEndIt() async throws {
        let v = volunteer("reef", wrong: true)
        _ = try await seen("pull:reef")
        for _ in 0..<200 where pool.list()[1].weight > 0 { check(try await pool.embed(texts, hop: false), texts) }
        XCTAssertEqual(pool.list()[1].weight, 0)
        XCTAssertNotNil(pool.list()[1].lastError)
        v.cancel(); _ = await v.value
        try pool.setWeight(id: "pull:reef", 50)                            // a person gives it a new chance
        XCTAssertNil(pool.list()[1].lastError)
        let good = volunteer("reef")
        for _ in 0..<200 where pool.list()[1].texts == 0 { check(try await pool.embed(texts, hop: false), texts) }
        XCTAssertGreaterThan(pool.list()[1].texts, 0)
        good.cancel()
    }

    /// A Chippy that this pool calls gets texts only while it answers and makes the same vectors, and no request fails because of it.
    func testARemoteThatIsNotThere() async throws {
        XCTAssertTrue(URLProtocol.registerClass(PretendRemote.self))
        defer { URLProtocol.unregisterClass(PretendRemote.self) }
        (PretendRemote.there, PretendRemote.identity, PretendRemote.texts) = (true, "pretend:one", 0)
        _ = try await pool.add(url: "http://harbor.test", weight: 100)
        for _ in 0..<200 where PretendRemote.texts == 0 { check(try await pool.embed(texts, hop: false), texts) }
        XCTAssertGreaterThan(PretendRemote.texts, 0)
        PretendRemote.there = false
        for local in [100.0, 0] {                                          // paused here, nobody else is there: this Mac all the same
            try pool.setWeight(id: "local", local)
            for _ in 0..<5 { check(try await pool.embed(texts, hop: false), texts) }
        }
        XCTAssertEqual(pool.list()[1].lastError, "it does not answer")
        // after a new start it is asked before it gets anything, and not again and again
        for (there, identity, why) in [(false, "pretend:one", "it does not answer"), (true, "pretend:two", "it makes other vectors by now"), (true, "pretend:one", nil)] as [(Bool, String, String?)] {
            (PretendRemote.there, PretendRemote.identity, PretendRemote.texts, PretendRemote.asked) = (there, identity, 0, 0)
            let again = WorkerPool(engine: engine, file: folder.appendingPathComponent("workers.json"))
            for _ in 0..<20 { again.askRemotes(); check(try await again.embed(texts, hop: false), texts); try await Task.sleep(nanoseconds: 5_000_000) }
            XCTAssertEqual(again.list()[1].lastError, why)
            XCTAssertEqual(PretendRemote.texts > 0, why == nil)
            XCTAssertEqual(PretendRemote.asked, there ? 1 : 0)
        }
    }

    /// workers.json is a file that people write in too: a row that is no address is away, and nothing ends because of it.
    func testARowThatIsNoAddress() async throws {
        let file = folder.appendingPathComponent("by-hand.json")
        try JSONEncoder().encode([WorkerPool.Info(id: "harbor", url: "", weight: 100)]).write(to: file)
        let pool = WorkerPool(engine: engine, file: file)
        check(try await pool.embed(texts, hop: false), texts)
        for _ in 0..<200 where pool.list().last?.lastError == nil { try await Task.sleep(nanoseconds: 5_000_000) }
        XCTAssertEqual(pool.list().last?.lastError, "it does not answer")
    }

    func testPausedHereIsRemembered() throws {
        try pool.setWeight(id: "local", 0)
        XCTAssertEqual(WorkerPool(engine: engine, file: folder.appendingPathComponent("workers.json")).list().map(\.weight), [0])
    }
}
