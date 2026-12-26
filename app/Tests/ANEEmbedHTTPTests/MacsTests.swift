import XCTest
@testable import ANEEmbedHTTP

final class MacsTests: XCTestCase {
    private func info(_ id: String, weight: Double = 100, texts: Int = 0, rate: Double = 0, silent: Double? = nil, url: String? = nil, error: String? = nil, inFlight: Int = 0) -> WorkerPool.Info {
        var i = WorkerPool.Info(id: id, url: url ?? (id == "local" ? nil : id), weight: weight)
        (i.texts, i.textsPerSecond, i.silentFor, i.lastError, i.inFlight) = (texts, rate, silent, error, inFlight)
        return i
    }
    private func list(_ pool: [WorkerPool.Info], _ helpers: [(String, HelperState)] = [], rate: Double = 0, after: Double = 0) -> [Mac] {
        Mac.list(name: "reef", rate: rate, pool: pool, helpers: helpers.map { (Helper(name: $0.0, ssh: "me@\($0.0)"), $0.1, Date(timeIntervalSince1970: 0)) }, now: Date(timeIntervalSince1970: after))
    }

    func testEachMacOnceWithItsNameAndState() {
        let macs = list([info("local", texts: 40), info("pull:lagoon", silent: 1), info("pull:tide", texts: 64, rate: 31, silent: 2), info("http://harbor.example:11436", url: "http://harbor.example:11436")], [("tide", .helping)], rate: 90)
        XCTAssertEqual(macs.map(\.name), ["reef", "tide", "lagoon", "harbor"])
        XCTAssertEqual(macs.map(\.kind), [.this, .helper, .guest, .peer])
        XCTAssertEqual(macs.map(\.word), ["working", "working", "ready", "ready"])
        XCTAssertEqual(macs.map(\.texts), [40, 64, 0, 0])
        XCTAssertEqual(macs[1].ssh, "me@tide")
        XCTAssertEqual(Mac.sentence(macs).0, "2 Macs are working.")
    }

    func testEveryStepOfJoining() {
        let steps: [(HelperState, String)] = [(.calling, "calling"), (.copying(nil), "sending the program"), (.copying(0.437), "sending the model 43%"), (.preparing, "getting ready"),
                                              (.helping, "getting ready"),      // the line is there, its first claim is not
                                              (.away("it does not answer"), "away"), (.failed("its disk is full"), "needs you"), (.off, "paused")]
        for (state, word) in steps { XCTAssertEqual(list([info("local")], [("tide", state)]).last?.word, word) }
        XCTAssertEqual(list([info("local"), info("pull:tide", silent: 0)], [("tide", .helping)]).last?.word, "ready")
        XCTAssertEqual([4, 40, 204].map { list([info("local")], [("tide", .preparing)], after: $0).last?.word }, ["getting ready", "getting ready, 40 s", "getting ready, 3 min 24 s"])
    }

    /// While this Mac gets ready, nobody is called yet: a paused one stays paused, the others wait.
    func testWhileThisMacWakesUp() {
        var off = Helper(name: "tide", ssh: "tide"); off.on = false
        let all: [(helper: Helper, state: HelperState, since: Date)] = [(Helper(name: "lagoon", ssh: "lagoon"), .off, Date()), (off, .off, Date())]
        XCTAssertEqual(Mac.list(name: "reef", rate: 0, pool: [info("local")], helpers: all, waking: true).map(\.word), ["ready", "waits for reef", "paused"])
        XCTAssertEqual(Mac.list(name: "reef", rate: 0, pool: [info("local")], helpers: all).map(\.word), ["ready", "paused", "paused"])
    }

    func testWhoIsNotThere() {
        XCTAssertEqual(list([info("local", weight: 0)])[0].state, .paused)
        XCTAssertEqual(list([info("pull:tide", silent: 200)])[0].state, .away("it has not asked for work for 3 min"))
        XCTAssertEqual(list([info("pull:tide", weight: 0, silent: 0, error: "wrong vectors")])[0].state, .failed("wrong vectors"))
        XCTAssertEqual(list([info("http://harbor:1", url: "http://harbor:1", error: "timed out")])[0].state, .away("timed out"))
    }

    /// Paused by a person: it says so, and can be let go on, whatever else it does.
    func testThisMacPaused() {
        let checks = list([info("local", weight: 0), info("pull:tide", rate: 99, silent: 0)], [("tide", .helping)], rate: 3)      // one text of every part is checked here
        XCTAssertEqual(checks.map(\.word), ["paused", "working"])
        XCTAssertEqual(checks[0].rate, 0)
        let fillsIn = list([info("local", weight: 0, rate: 80, inFlight: 1)], rate: 80)[0]
        XCTAssertEqual(fillsIn.word, "paused"); XCTAssertEqual(fillsIn.rate, 80)
    }

    /// An error that has passed does not stick, and who was cut off for wrong answers does not come back by itself.
    func testWhatThePoolKnowsBetter() {
        func tide(_ i: WorkerPool.Info) -> Mac { list([info("local"), i], [("tide", .away("this worker sent 3 bad answers"))])[1] }
        XCTAssertEqual(tide(info("pull:tide", silent: 3, error: "did not answer in 60 s")).word, "ready")
        XCTAssertEqual(tide(info("pull:tide", weight: 0, silent: 40, error: "spot check failed")).state, .failed("spot check failed"))
        XCTAssertEqual(tide(info("pull:tide", silent: 40)).state, .away("this worker sent 3 bad answers"))
        XCTAssertEqual(list([info("local")], [("tide", .away("the line ended"))])[1].state, .away("the line ended"))
    }

    func testTheCommandToType() {
        let mac = list([info("local")], [("tide", .failed(LineError.of(code: 255, "me@tide: Permission denied (publickey).", ssh: "me@tide").text))])[1]
        XCTAssertEqual(mac.command, "ssh-copy-id me@tide")
        XCTAssertEqual(Mac.sentence([mac]).1, "tide needs you: it knows no key of this Mac.")
        XCTAssertNil(list([info("local")], [("tide", .failed("its disk is full"))])[1].command)
    }

    /// The pool forgets a Mac that leaves. What it has done stays done.
    func testDone() {
        var d = Done()
        XCTAssertEqual([10, 25, 0, 0, 7].map { d.count("tide", $0) }, [10, 25, 25, 25, 32])
        XCTAssertEqual(d.count("reef", 5), 5)
        XCTAssertEqual(d.count("tide", 9), 34)
        XCTAssertEqual(d.all, 39)
    }

    func testTheSentence() {
        func say(_ pool: [WorkerPool.Info], _ helpers: [(String, HelperState)] = [], rate: Double = 0) -> String { let s = Mac.sentence(list(pool, helpers, rate: rate)); return s.0 + " " + s.1 }
        let tide = info("pull:tide", silent: 0)
        XCTAssertEqual(say([info("local")]), "Ready. Waiting for texts to turn into vectors.")
        XCTAssertEqual(say([info("local"), tide], [("tide", .helping)]), "Ready, 2 Macs. Waiting for texts to turn into vectors.")
        XCTAssertEqual(say([info("local")], rate: 50), "reef is working. Turning texts into vectors.")
        XCTAssertEqual(say([info("local")], [("tide", .copying(0.5))]), "Ready. tide is joining: sending the model 50%…")
        XCTAssertEqual(say([info("local")], [("tide", .away("x"))]), "Ready. tide is away and comes back by itself.")
        XCTAssertEqual(say([info("local")], [("tide", .failed("it does not answer"))]), "Ready. tide needs you: it does not answer.")
        XCTAssertEqual(say([info("local"), info("pull:lagoon", silent: 200)]), "Ready. lagoon is away. It comes back when its join command runs again.")
        XCTAssertEqual(say([info("local", weight: 0)]), "Paused. Who needs vectors gets them all the same: reef helps out.")
    }

    func testMacsThatCouldBeAsked() {
        let status = Data("""
        {"Self": {"UserID": 7}, "Peer": {
          "a": {"DNSName": "tide.example.ts.net.", "OS": "macOS", "Online": true, "UserID": 7, "TailscaleIPs": ["100.64.0.2"]},
          "b": {"DNSName": "lagoon.example.ts.net.", "OS": "macOS", "Online": true, "UserID": 7, "TailscaleIPs": ["100.64.0.3"]},
          "c": {"DNSName": "harbor.example.ts.net.", "OS": "macOS", "Online": true, "UserID": 7, "TailscaleIPs": ["100.64.0.4"]},
          "d": {"DNSName": "asleep.example.ts.net.", "OS": "macOS", "Online": false, "UserID": 7},
          "e": {"DNSName": "server.example.ts.net.", "OS": "linux", "Online": true, "UserID": 7},
          "f": {"DNSName": "somebody.example.ts.net.", "OS": "macOS", "Online": true, "UserID": 8}}}
        """.utf8)
        let config = """
        Include other
        Host *
          User nobody
        Host sea-tide tide2
          HostName tide.example.ts.net
        Host=lagoon
          User me
        Match host x
          HostName 100.64.0.4
        """
        let found = Nearby.macs(status: status, config: config)
        XCTAssertEqual(found.map(\.name), ["harbor", "lagoon", "tide"])
        XCTAssertEqual(found.map(\.ssh), ["harbor.example.ts.net", "lagoon", "sea-tide"])
        XCTAssertTrue(Nearby.macs(status: Data("no".utf8), config: config).isEmpty)
    }

    func testTwoMacsWithOneShortName() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("helpers-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        let h = Helpers(file: file)
        XCTAssertEqual(["me@mini.a", "you@mini.b", "me@mini.c", "me@mini.a"].map { h.add(ssh: $0).name }, ["mini", "mini-2", "mini-3", "mini"])
        XCTAssertEqual(h.list.count, 3)
        XCTAssertEqual(h.add(ssh: "you@Mini.a").name, "mini")              // the same Mac, and somebody else signs in there
        XCTAssertEqual(h.list.map(\.helper.ssh), ["you@Mini.a", "you@mini.b", "me@mini.c"])
        XCTAssertEqual(h.add(ssh: "sea-tide", name: "tide").name, "tide")  // known by another name than ssh calls it
    }
}
