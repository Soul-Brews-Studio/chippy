import XCTest
@testable import ANEEmbedHTTP

final class HelpersTests: XCTestCase {
    private var folder: URL!
    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("helpers \(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder.appendingPathComponent("home"), withIntermediateDirectories: true)
    }
    override func tearDownWithError() throws {
        HelperLine.sshProgram = "/usr/bin/ssh"
        try FileManager.default.removeItem(at: folder)
    }
    private func write(_ name: String, _ text: String, mode: Int = 0o644) throws -> URL {
        let f = folder.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: f)
        try FileManager.default.setAttributes([.posixPermissions: mode], ofItemAtPath: f.path)
        return f
    }
    private func read(_ name: String) -> String? { try? String(contentsOf: folder.appendingPathComponent(name), encoding: .utf8) }

    func testWhatSshMayGet() {
        for (typed, target, name) in [("mini", "mini", "mini"), (" ssh me@Mini.example.ts.net ", "me@Mini.example.ts.net", "mini"), ("100.64.0.7", "100.64.0.7", "100.64.0.7"), ("me@100.64.0.7", "me@100.64.0.7", "100.64.0.7")] {
            XCTAssertEqual(Helper.target(typed), target)
            XCTAssertEqual(Helper.name(of: target), name)
        }
        for bad in ["", " ", "-oProxyCommand=x", "me@-oProxyCommand=x", "mini; rm x", "mini reef", "mini$(x)", "a@b@c", "mini\nreef", "http://mini", "มินิ", String(repeating: "a", count: 201)] {
            XCTAssertNil(Helper.target(bad), bad)
        }
    }

    func testTheReasonInWords() {
        func of(_ code: Int32, _ last: String) -> LineError { .of(code: code, last, ssh: "me@mini") }
        XCTAssertEqual(of(255, "me@mini: Permission denied (publickey).").text, "it knows no key of this Mac. Once in Terminal: ssh-copy-id me@mini")
        XCTAssertEqual(of(255, "Host key verification failed.").text, "this Mac does not know its key. Once in Terminal: ssh me@mini")
        let away = of(255, "ssh: connect to host mini port 22: Operation timed out")
        XCTAssertTrue(away.takesAPerson && away.mayPass)                   // a typing error at first; asleep, once it has worked
        XCTAssertFalse(of(255, "Connection to mini closed by remote host.").takesAPerson)
        XCTAssertEqual(of(3, "").text, "the line ended (3)")
        let broken = of(1, "ane-embed: no model here")
        XCTAssertTrue(broken.takesAPerson && !broken.mayPass)
        XCTAssertEqual(broken.text, "no model here")
    }

    /// The question is asked of a pretend home here, with the shell that ssh starts there.
    private func look() throws -> Remote {
        let p = Process(), out = Pipe()
        (p.executableURL, p.arguments, p.standardOutput) = (URL(fileURLWithPath: "/bin/sh"), ["-c", HelperLine.look(model: "model-a", identity: "pretend:0123456789abcdef")], out)
        p.environment = ["HOME": folder.appendingPathComponent("home").path, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"]
        try p.run()
        let d = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        XCTAssertEqual(p.terminationStatus, 0)
        return try Remote(String(decoding: d, as: UTF8.self))
    }

    func testWhatIsThere() throws {
        var r = try look()
        XCTAssertEqual(r.arch, "arm64"); XCTAssertGreaterThan(r.macOS, 13); XCTAssertGreaterThan(r.freeKB, 0)
        XCTAssertNil(r.program); XCTAssertNil(r.model)
        let program = try write("home/ane-volunteer/ane-embed", "#!/bin/sh\n", mode: 0o755)
        _ = try write("home/ane-volunteer/model-a/manifest.json", #"{"vector_space_identity": "pretend:0123456789abcdef"}"#)
        r = try look()
        XCTAssertEqual(r.program, try HelperLine.sum(program))
        XCTAssertNil(r.model)                                              // no kit-id: that copy broke off
        _ = try write("home/ane-volunteer/kit-id", "456789abcdef\n")
        XCTAssertEqual(try look().model, "ane-volunteer/model-a")
        _ = try write("home/Library/Application Support/ANEEmbed/model-a/embed_scaled.f16", "x")
        _ = try write("home/Library/Application Support/ANEEmbed/model-a/manifest.json", #"{"vector_space_identity": "another"}"#)
        XCTAssertEqual(try look().model, "ane-volunteer/model-a")          // it makes other vectors
        _ = try write("home/Library/Application Support/ANEEmbed/model-a/manifest.json", #"{"vector_space_identity": "pretend:0123456789abcdef"}"#)
        XCTAssertEqual(try look().model, "Library/Application Support/ANEEmbed/model-a")
    }

    /// Everything but the network: a pretend ssh runs the command here, in a pretend home, and names a port for the way back.
    private func pretendSsh(_ more: String = "", back: String = "Allocated port 40404 for remote forward to 127.0.0.1:7") throws {
        let ssh = try write("ssh", """
        #!/bin/sh
        echo "$*" >> "\(folder.path)/calls"
        \(more)
        for last; do :; done
        # as a real one: when ssh ends, the far end is not killed, its input ends
        in="\(folder.path)/in.$$"; mkfifo "$in"; trap 'gone=1; kill $c 2>/dev/null' TERM
        exec 3<> "$in"    # held until both ends are open: else a signal in between leaves the far end waiting for a writer for ever
        (exec 3>&- > "$in"; : > "$in.w"; exec cat) <&0 & c=$!
        (trap '' TERM; exec 3>&- < "$in"; : > "$in.r"; HOME="\(folder.path)/home" exec /bin/sh -c "$last") & far=$!    # another Mac: a signal here does not reach it
        until { [ -e "$in.w" ] || [ -n "$gone" ]; } && [ -e "$in.r" ]; do sleep 0.01; done; exec 3>&-
        case "$*" in *" -R "*) echo "\(back)" >&2;; esac
        wait $far; code=$?; if [ $code -gt 128 ]; then wait $far; code=$?; fi
        kill $c 2>/dev/null; exit $code
        """, mode: 0o755)
        HelperLine.sshProgram = ssh.path
    }
    private func kit() throws -> (program: URL, model: URL) {
        let program = try write("app/ane-embed", """
        #!/bin/sh
        echo "$@" > "$HOME/arguments"; IFS= read -r invite; echo "$invite" > "$HOME/invite"
        echo "joined http://127.0.0.1:40404 as reef: asking for work, 2 chunks at a time"; cat > /dev/null; echo over > "$HOME/over"
        """, mode: 0o755)
        _ = try write("support/model-a/manifest.json", #"{"vector_space_identity": "pretend:one"}"#)
        _ = try write("support/model-a/packages/large", "not sent")
        _ = try write("support/model-a/tokenizer/words", String(repeating: "word ", count: 50_000))
        return (program, folder.appendingPathComponent("support/model-a"))
    }
    private func until(_ what: String, _ seconds: Double = 8, _ yes: () -> Bool) async throws {
        let end = Date().addingTimeInterval(seconds)
        while !yes() { if Date() > end { return XCTFail("never: \(what)") }; try await Task.sleep(nanoseconds: 20_000_000) }
    }

    func testAMacIsBroughtIn() async throws {
        try pretendSsh()
        let (program, model) = try kit()
        let pool = WorkerPool(engine: PretendEngine(), file: folder.appendingPathComponent("workers.json"))
        let file = folder.appendingPathComponent("helpers.json")
        let helpers = Helpers(file: file)
        helpers.add(Helper(name: "reef", ssh: "me@reef"))
        helpers.open(pool: pool, door: 7, program: program, model: model)
        try await until("helping") { helpers.list.first?.state == .helping }
        XCTAssertEqual(try look().program, try HelperLine.sum(program))
        XCTAssertEqual(read("home/ane-volunteer/model-a/tokenizer/words")?.count, 250_000)
        XCTAssertNil(read("home/ane-volunteer/model-a/packages/large"))
        XCTAssertEqual(read("home/ane-volunteer/kit-id"), "pretend:one\n")
        // the key came over the line, and stands in no command
        try await until("the invite") { read("home/invite") != nil }
        let invite = try XCTUnwrap(Volunteer.parseInvite(read("home/invite")!.trimmingCharacters(in: .newlines)))
        XCTAssertEqual(invite.0.absoluteString, "http://127.0.0.1:40404")
        XCTAssertTrue(pool.admits(token: invite.1, name: "reef"))
        XCTAssertFalse(read("calls")!.contains(invite.1)); XCTAssertFalse(read("home/arguments")!.contains(invite.1))
        XCTAssertTrue(read("home/arguments")!.hasPrefix("join - --name reef --workers 1 --assets"))
        // remembered, for this account only
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? Int, 0o600)
        XCTAssertEqual(Helpers(file: file).list.map(\.helper), [Helper(name: "reef", ssh: "me@reef", worked: true)])
        // paused: the program over there ends with its line, and the key with it
        helpers.set("reef", on: false)
        try await until("the end of the program over there") { read("home/over") != nil }
        XCTAssertFalse(pool.admits(token: invite.1, name: "reef"))
        XCTAssertEqual(helpers.list.first?.state, .off)
        // no line takes the key agent or the screen along, and only the one that needs a way back opens one
        for call in read("calls")!.split(separator: "\n") where call.contains("BatchMode") {
            XCTAssertTrue(call.hasPrefix("-a -x "), String(call.prefix(60)))
            XCTAssertNotEqual(call.contains(" -R "), call.contains("ClearAllForwardings=yes"))
        }
        // the second time nothing is copied
        let calls = { [self] in read("calls")!.components(separatedBy: "-T -o BatchMode").count }
        let before = calls()
        try FileManager.default.removeItem(at: folder.appendingPathComponent("home/over"))
        helpers.set("reef", on: true)
        helpers.open(pool: pool, door: 7, program: program, model: model)
        try await until("helping again") { helpers.list.first?.state == .helping }
        XCTAssertEqual(calls() - before, 2)
        helpers.endAll()
        try await until("the end of the program over there") { read("home/over") != nil }
        helpers.forget("reef")
        XCTAssertTrue(Helpers(file: file).list.isEmpty)
    }

    /// A copy that breaks off leaves nothing on the other Mac, and one that arrives takes the place of what was there.
    func testNothingIsLeftOfACopy() async throws {
        let (program, model) = try kit()
        func there() throws -> [String] { try FileManager.default.contentsOfDirectory(atPath: folder.appendingPathComponent("home/ane-volunteer").path).sorted() }
        _ = try write("home/ane-volunteer/model-a/manifest.json", #"{"vector_space_identity": "another"}"#)
        let helpers = Helpers(file: folder.appendingPathComponent("helpers.json")), pool = WorkerPool(engine: PretendEngine(), file: folder.appendingPathComponent("workers.json"))
        helpers.add(Helper(name: "reef", ssh: "me@reef"))
        try pretendSsh(#"case "$*" in *"tar -xf"*) for last; do :; done; head -c 90000 | HOME="\#(folder.path)/home" /bin/sh -c "$last" 2>/dev/null; echo "Connection to reef closed by remote host." >&2; exit 255;; esac"#)
        helpers.open(pool: pool, door: 7, program: program, model: model)
        try await until("the end of the copy") { if case .away = helpers.list.first?.state { return true } else { return false } }
        XCTAssertEqual(try there(), ["ane-embed", "model-a"])
        XCTAssertEqual(read("home/ane-volunteer/model-a/manifest.json"), #"{"vector_space_identity": "another"}"#)
        helpers.end("reef")
        try pretendSsh()
        helpers.open(pool: pool, door: 7, program: program, model: model)
        try await until("helping") { helpers.list.first?.state == .helping }
        XCTAssertEqual(try there(), ["ane-embed", "kit-id", "model-a"])
        XCTAssertEqual(read("home/ane-volunteer/model-a/manifest.json"), #"{"vector_space_identity": "pretend:one"}"#)
        helpers.endAll()
        try await until("the end of the program over there") { read("home/over") != nil }
    }

    /// What the ssh config has for that Mac besides, and what of it does not work right now, is none of this line's business.
    func testForwardsOfTheSshConfigDoNotEndTheLine() async throws {
        try pretendSsh(#"case "$*" in *" -R "*) printf 'bind [127.0.0.1]:8080: Address already in use\nCould not request local forwarding.\nWarning: remote port forwarding failed for listen port 8080\nAllocated port 50505 for remote forward to 127.0.0.1:9\n' >&2;; esac"#)
        let (program, model) = try kit()
        let helpers = Helpers(file: folder.appendingPathComponent("helpers.json"))
        helpers.add(Helper(name: "reef", ssh: "me@reef"))
        helpers.open(pool: WorkerPool(engine: PretendEngine(), file: folder.appendingPathComponent("workers.json")), door: 7, program: program, model: model)
        try await until("helping") { helpers.list.first?.state == .helping }
        try await until("the invite") { read("home/invite") != nil }
        XCTAssertTrue(read("home/invite")!.hasPrefix("anejoin://127.0.0.1:40404/"))
        helpers.endAll()
        try await until("the end of the program over there") { read("home/over") != nil }
    }

    func testAMacWhoseSshAllowsNoWayBack() async throws {
        try pretendSsh(back: "Warning: remote port forwarding failed for listen port 0")
        let (program, model) = try kit()
        let helpers = Helpers(file: folder.appendingPathComponent("helpers.json"))
        helpers.add(Helper(name: "reef", ssh: "me@reef"))
        helpers.open(pool: WorkerPool(engine: PretendEngine(), file: folder.appendingPathComponent("workers.json")), door: 7, program: program, model: model)
        try await until("the reason") { helpers.list.first?.state == .failed("its ssh allows no forwarding") }
        try await until("the end of the program over there") { read("home/over") != nil }       // it does not wait for an invite that cannot come
        XCTAssertEqual(read("home/invite"), "\n")
        helpers.endAll()
    }

    func testAMacThatDoesNotLetUsIn() async throws {
        try pretendSsh(#"echo "me@reef: Permission denied (publickey)." >&2; exit 255"#)
        let (program, model) = try kit()
        let helpers = Helpers(file: folder.appendingPathComponent("helpers.json"))
        helpers.add(Helper(name: "reef", ssh: "me@reef", worked: true))
        helpers.open(pool: WorkerPool(engine: PretendEngine(), file: folder.appendingPathComponent("workers.json")), door: 7, program: program, model: model)
        try await until("the reason") { helpers.list.first?.state == .failed("it knows no key of this Mac. Once in Terminal: ssh-copy-id me@reef") }
        helpers.endAll()
    }

    func testAMacThatIsAsleepIsCalledAgain() async throws {
        try pretendSsh(#"echo "ssh: connect to host reef port 22: Operation timed out" >&2; exit 255"#)
        let (program, model) = try kit()
        let pool = WorkerPool(engine: PretendEngine(), file: folder.appendingPathComponent("workers.json"))
        for (worked, state) in [(true, HelperState.away("it does not answer")), (false, .failed("it does not answer"))] {
            let helpers = Helpers(file: folder.appendingPathComponent("helpers.json"))
            helpers.add(Helper(name: "reef", ssh: "me@reef", worked: worked))
            helpers.open(pool: pool, door: 7, program: program, model: model)
            try await until("\(state)") { helpers.list.first?.state == state }
            helpers.endAll()
        }
    }
}
