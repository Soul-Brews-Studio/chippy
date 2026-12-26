import ANEEmbedCore
import CryptoKit
import Foundation

/// A Mac that helps because somebody here asked it to, over ssh. `ssh` is what ssh is given; `name` is what people see.
public struct Helper: Codable, Equatable, Identifiable, Sendable {
    public var name: String
    public var ssh: String
    public var on: Bool                     // it shall help whenever this app runs
    public var worked: Bool                 // it has helped before: when it does not answer it is only away
    public var id: String { name }

    public init(name: String, ssh: String, on: Bool = true, worked: Bool = false) { (self.name, self.ssh, self.on, self.worked) = (name, ssh, on, worked) }

    /// What a person typed, or nil when ssh must not get it: a name of the ssh config, a host, an address, with or without "user@".
    public static func target(_ typed: String) -> String? {
        var t = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.hasPrefix("ssh ") { t = t.dropFirst(4).trimmingCharacters(in: .whitespaces) }
        return t.wholeMatch(of: #/[A-Za-z0-9_][A-Za-z0-9._-]*(@[A-Za-z0-9_][A-Za-z0-9._-]*)?/#) == nil || t.count > 200 ? nil : t
    }

    /// The short name in it: "me@mini.example.ts.net" is "mini"; an address stays whole.
    public static func name(of target: String) -> String {
        let host = target.split(separator: "@").last.map(String.init) ?? target
        return host.allSatisfy({ $0.isNumber || $0 == "." }) ? host : WorkerPool.clean(String(host.split(separator: ".").first ?? "")).lowercased()
    }
}

/// How far a line is, for a person.
public enum HelperState: Equatable, Sendable {
    case calling                            // looking what is there
    case copying(Double?)                   // the program, then the model, 0...1; only the first time
    case preparing                          // its Neural Engine gets the model ready
    case helping
    case away(String)                       // no line right now; it tries again by itself
    case failed(String)                     // it takes a person
    case off
}

/// One ssh line to one Mac. This app opens it and starts `ane-embed join` at the other end, and both end together. Nothing listens on the
/// network: the other Mac reaches the pool through the line, by a door that knows only the work calls (EmbedServer.openDoor), with a key
/// that is made for this line and ends with it. The key goes over standard input: no command line and no log shows it.
///
/// What it puts on the other Mac, all in ~/ane-volunteer: the program `ane-embed` (this app's own), and the model unless it is there.
public final class HelperLine: @unchecked Sendable {
    public let helper: Helper
    private let pool: WorkerPool, door: UInt16, program: URL, model: URL
    private let told: @Sendable (HelperState) -> Void
    private let lock = NSLock()
    private var process: Process?, task: Task<Void, Never>?, key: String?, ended = false, refused = false, worked: Bool
    /// What runs as ssh; a test puts something else here.
    nonisolated(unsafe) static var sshProgram = "/usr/bin/ssh"

    /// `door`: the port of EmbedServer.openDoor. `program`: ane-embed. `model`: the folder of this pool's model.
    public init(_ helper: Helper, pool: WorkerPool, door: UInt16, program: URL, model: URL, told: @escaping @Sendable (HelperState) -> Void) {
        (self.helper, self.pool, self.door, self.program, self.model, self.told) = (helper, pool, door, program, model, told)
        worked = helper.worked
    }

    public func start() {
        task = Task { [weak self] in await self?.live() }
    }

    /// Ends the line, and with it the program at the other end.
    public func stop() {
        let key = lock.withLock { () -> String? in ended = true; process?.terminate(); process = nil; return self.key }
        task?.cancel()
        if let key { pool.dismiss(helper.name, key: key) }
        told(.off)
    }

    private var over: Bool { lock.withLock { ended } }

    /// Calls, and calls again after 5 s, 15 s, 45 s ... two minutes at most, until somebody ends it or it takes a person.
    private func live() async {
        var pause = 5.0
        while !over, !Task.isCancelled {
            let began = Date()
            do {
                try await once()
                say(.away("the line ended"))
            } catch let e as LineError {
                if e.takesAPerson, !(e.mayPass && lock.withLock { worked }) { return say(.failed(e.text)) }
                say(.away(e.text))
            } catch is CancellationError { return } catch { say(.away(String(describing: error))) }
            if Date().timeIntervalSince(began) > 120 { pause = 5 }
            try? await Task.sleep(nanoseconds: UInt64(pause * 1e9))
            pause = min(pause * 3, 120)
        }
    }

    private var last: HelperState?
    private func say(_ s: HelperState) {
        let new = lock.withLock { () -> Bool in defer { last = s }; return !ended && last != s }
        if new { told(s) }
    }

    private func once() async throws {
        say(.calling)
        let there = try Remote(try await run(Self.look(model: model.lastPathComponent, identity: pool.engine.identity), copying: nil))
        guard there.arch == "arm64" else { throw LineError("it has no Neural Engine (\(there.arch))", person: true) }
        guard there.macOS >= 15 else { throw LineError("it needs macOS 15 or later, and has \(there.macOS)", person: true) }
        if there.program != (try Self.sum(program)) {
            say(.copying(nil))
            let got = try await run("umask 077; D=\"$HOME/ane-volunteer\"; mkdir -p \"$D\" && cat > \"$D/ane-embed.new\" && chmod 700 \"$D/ane-embed.new\" && mv \"$D/ane-embed.new\" \"$D/ane-embed\" && shasum -a 256 \"$D/ane-embed\"",
                                    copying: ("/bin/cat", [program.path]))
            guard got.contains(try Self.sum(program)) else { throw LineError("the program did not arrive whole") }
        }
        var folder = there.model
        if folder == nil {
            let size = Self.size(model)
            guard there.freeKB > size / 1024 * 5 / 4 else { throw LineError("it has too little room for the model (\(size / 1_000_000) MB)", person: true) }
            say(.copying(0))
            let name = model.lastPathComponent
            // unpacked beside the place, then moved: a copy that breaks off never looks like a whole one, and leaves nothing behind. The model
            // that was there makes other vectors, so it goes too
            _ = try await run("""
                umask 077; D="$HOME/ane-volunteer"; N="$D/.new-$$"; trap 'rm -rf "$N"' EXIT
                find "$D" -maxdepth 1 -name ".new-*" -mmin +1440 -exec rm -rf {} + 2>/dev/null
                mkdir -p "$N" && tar -xf - -C "$N" && { [ ! -e "$D/\(name)" ] || mv "$D/\(name)" "$N/before"; } && mv "$N/\(name)" "$D/\(name)" &&
                echo \(Self.short(pool.engine.identity)) > "$D/kit-id"
                """,
                              copying: ("/usr/bin/tar", ["-cf", "-", "--exclude", "packages", "-C", model.deletingLastPathComponent().path, name])) { [weak self] sent in
                self?.say(.copying(min(Double(sent) / Double(max(size, 1)), 0.99)))
            }
            folder = "ane-volunteer/\(name)"
        }
        try await help(model: folder!)
    }

    /// The line on which it helps. Returns when the line has ended.
    private func help(model: String) async throws {
        say(.preparing)
        let key = pool.admit(helper.name)
        lock.withLock { self.key = key; refused = false }
        defer { pool.dismiss(helper.name, key: key) }
        let input = Pipe()
        let errors = Tail()
        // the other end tells which port it took; only then the invite can be written. The ssh config may have forwards of its own for that
        // Mac, and one whose port is taken must not end this line: so ssh goes on, and only the way back (listen port 0) counts here
        let code = try await ssh(["-o", "ExitOnForwardFailure=no", "-R", "127.0.0.1:0:127.0.0.1:\(door)"],
                                 "exec \"$HOME/ane-volunteer/ane-embed\" join - --name \(WorkerPool.clean(helper.name)) --workers 1 --assets \"$HOME/\(model)\"", input: input) { [weak self] line in
            guard let self, !self.lock.withLock({ self.refused }) else { return }
            if line.contains("remote port forwarding failed for listen port 0") {
                self.lock.withLock { () -> Process? in self.refused = true; return self.process }?.terminate()       // the program there would wait for ever
            } else if let m = line.firstMatch(of: #/Allocated port (\d+) for remote forward to 127\.0\.0\.1:(\d+)/#), m.2 == "\(self.door)" {
                let port = m.1
                Self.quiet(input.fileHandleForWriting)
                try? input.fileHandleForWriting.write(contentsOf: Data("anejoin://127.0.0.1:\(port)/\(key)\n".utf8))
            } else if line.hasPrefix("joined ") || line.contains("  part ") {
                self.lock.withLock { self.worked = true }
                self.say(.helping)
            } else if let why = line.firstMatch(of: #/  error \(slot \d+\): (.*); retrying in/#)?.1 {
                self.say(.away(String(why.prefix(160))))       // the program tries again by itself, on the same line
            } else { errors.add(line) }
        }
        try? input.fileHandleForWriting.close()
        if over { throw CancellationError() }
        throw LineError.of(code: code, lock.withLock { refused } ? "remote port forwarding failed" : errors.last, ssh: helper.ssh)
    }

    // MARK: ssh

    /// Runs one command over there and returns what it printed. `copying`: a program here whose output becomes its input.
    private func run(_ command: String, copying: (String, [String])?, sent: @escaping @Sendable (Int) -> Void = { _ in }) async throws -> String {
        let input = Pipe(), all = Tail(most: 200), source = Process()
        if let (program, arguments) = copying {
            let out = Pipe()
            (source.executableURL, source.arguments, source.standardOutput, source.standardError) = (URL(fileURLWithPath: program), arguments, out, FileHandle.nullDevice)
            source.environment = ["COPYFILE_DISABLE": "1", "PATH": "/usr/bin:/bin"]     // no ._ files in the archive
            try source.run()
            Self.quiet(input.fileHandleForWriting)
            Thread.detachNewThread {
                var n = 0, at = Date.distantPast
                while let d = try? out.fileHandleForReading.read(upToCount: 1 << 20), !d.isEmpty, (try? input.fileHandleForWriting.write(contentsOf: d)) != nil {
                    n += d.count
                    if Date().timeIntervalSince(at) > 0.5 { at = Date(); sent(n) }
                }
                try? input.fileHandleForWriting.close()
            }
        } else { try? input.fileHandleForWriting.close() }
        let code = try await ssh(["-o", "ClearAllForwardings=yes"], "exec /bin/sh -c '\(command.replacingOccurrences(of: "'", with: "'\\''"))'", input: input) { all.add($0) }
        if source.isRunning { source.terminate() }
        if over { throw CancellationError() }
        guard code == 0 else { throw LineError.of(code: code, all.last, ssh: helper.ssh) }
        return all.text
    }

    /// One ssh, its lines as they come (both outputs), its exit code. It never asks anything: there is nobody to answer. And it takes neither
    /// the key agent nor the screen of this Mac along (-a -x), whatever the ssh config says: the line is open for as long as this app runs.
    private func ssh(_ options: [String], _ command: String, input: Pipe, line: @escaping @Sendable (String) -> Void) async throws -> Int32 {
        let p = Process(), out = Pipe(), cut = Cutter(line)
        p.executableURL = URL(fileURLWithPath: Self.sshProgram)
        p.arguments = ["-a", "-x", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "LogLevel=INFO", "-o", "ControlMaster=no", "-o", "ControlPath=none", "-o", "RemoteCommand=none"] + options + ["--", helper.ssh, command]
        (p.standardInput, p.standardOutput, p.standardError) = (input, out, out)
        return try await withCheckedThrowingContinuation { c in
            let done = Once(c), end = DispatchGroup()
            end.enter(); end.enter()
            out.fileHandleForReading.readabilityHandler = { h in
                let d = h.availableData
                if d.isEmpty { h.readabilityHandler = nil; cut.end(); end.leave() } else { cut.add(d) }
            }
            p.terminationHandler = { p in
                end.leave()
                // whoever ssh itself started (ProxyJump) may hold the output a little longer: do not wait for it
                DispatchQueue.global().asyncAfter(deadline: .now() + 3) { done(.success(p.terminationStatus)) }
            }
            do {
                try lock.withLock {
                    if ended { throw CancellationError() }
                    try p.run()
                    process = p
                }
            } catch {
                out.fileHandleForReading.readabilityHandler = nil
                p.terminationHandler = nil
                return done(.failure(error))
            }
            try? out.fileHandleForWriting.close()
            try? input.fileHandleForReading.close()
            end.notify(queue: .global()) { done(.success(p.terminationStatus)) }
        }
    }

    // MARK: small parts

    /// The question to the other Mac, one answer per line. The model counts only when it makes the same vectors, and is whole.
    static func look(model: String, identity: String) -> String {
        """
        D="$HOME/ane-volunteer"; echo "arch $(uname -m)"; echo "macos $(sw_vers -productVersion)"; echo "free $(df -k "$HOME" | awk "END{print \\$4}")"
        [ -x "$D/ane-embed" ] && echo "program $(shasum -a 256 "$D/ane-embed" | cut -d " " -f 1)"
        A="Library/Application Support/ANEEmbed/\(model)"; grep -qF "\(identity)" "$HOME/$A/manifest.json" 2>/dev/null && [ -s "$HOME/$A/embed_scaled.f16" ] && echo "model $A"
        grep -qF "\(identity)" "$D/\(model)/manifest.json" 2>/dev/null && [ "$(cat "$D/kit-id" 2>/dev/null)" = "\(short(identity))" ] && echo "model ane-volunteer/\(model)"
        exit 0
        """
    }
    /// The last twelve characters of a vector space's name, as the join kit writes them into ~/ane-volunteer/kit-id.
    static func short(_ identity: String) -> String { String(identity.suffix(12)) }

    static func sum(_ file: URL) throws -> String {
        SHA256.hash(data: try Data(contentsOf: file, options: .alwaysMapped)).map { String(format: "%02x", $0) }.joined()
    }

    static func size(_ folder: URL) -> Int {
        var n = 0
        let all = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.fileSizeKey])
        while let f = all?.nextObject() as? URL {
            if f.lastPathComponent == "packages" { all?.skipDescendants(); continue }
            n += (try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        }
        return n
    }

    /// A write after the other end has gone is an error, and no signal that ends this app.
    private static func quiet(_ h: FileHandle) { _ = fcntl(h.fileDescriptor, F_SETNOSIGPIPE, 1) }
}

/// What the other Mac answered to `look`.
struct Remote: Equatable {
    var arch = "", macOS = 0, freeKB = 0, program: String?, model: String?

    init(_ text: String) throws {
        for line in text.split(separator: "\n") {
            let p = line.split(separator: " ", maxSplits: 1).map(String.init)
            guard p.count == 2 else { continue }
            switch p[0] {
            case "arch": arch = p[1]
            case "macos": macOS = Int(p[1].split(separator: ".").first ?? "") ?? 0
            case "free": freeKB = Int(p[1]) ?? 0
            case "program": program = p[1]
            case "model": model = model ?? p[1]
            default: break
            }
        }
        guard !arch.isEmpty else { throw LineError("it gave no answer that this app understands", person: true) }
    }
}

/// Why there is no line, in words for a person.
struct LineError: Error, Equatable {
    var text: String
    var takesAPerson: Bool        // trying again changes nothing
    var mayPass = false           // unless it has worked before: then the Mac is asleep, or elsewhere
    init(_ text: String, person: Bool = false, mayPass: Bool = false) { (self.text, takesAPerson, self.mayPass) = (text, person, mayPass) }

    /// What stands before a command that a person can type.
    static let inTerminal = "Once in Terminal: "

    /// `ssh`: what ssh was given. The commands name it, for ssh keeps what it learns under that name.
    static func of(code: Int32, _ last: String, ssh: String) -> LineError {
        let l = last.lowercased()
        if l.contains("permission denied") { return .init("it knows no key of this Mac. \(inTerminal)ssh-copy-id \(ssh)", person: true) }
        if l.contains("host key verification failed") || l.contains("remote host identification") { return .init("this Mac does not know its key. \(inTerminal)ssh \(ssh)", person: true) }
        if l.contains("could not resolve") { return .init("there is no Mac with this name", person: true, mayPass: true) }
        if l.contains("timed out") || l.contains("no route") || l.contains("is down") { return .init("it does not answer", person: true, mayPass: true) }
        if l.contains("connection refused") { return .init("it does not take ssh. Turn on Remote Login there", person: true, mayPass: true) }
        if l.contains("remote port forwarding failed") { return .init("its ssh allows no forwarding", person: true) }
        if l.contains("no space left") { return .init("its disk is full", person: true) }
        if code == 1 || code == 2, last.hasPrefix("ane-embed: ") { return .init(String(last.dropFirst("ane-embed: ".count).prefix(160)), person: true) }   // it cannot start there: no use to try all the time
        return .init(last.isEmpty ? "the line ended (\(code))" : String(last.prefix(160)))
    }
}

/// The last lines that came.
private final class Tail: @unchecked Sendable {
    private let lock = NSLock(), most: Int
    private var lines: [String] = []
    init(most: Int = 20) { self.most = most }
    func add(_ s: String) { lock.withLock { lines.append(s); if lines.count > most { lines.removeFirst() } } }
    var last: String { lock.withLock { lines.last { !$0.hasPrefix("** ") } ?? "" } }      // ssh's own notes begin like that
    var text: String { lock.withLock { lines.joined(separator: "\n") } }
}

/// Cuts a stream of bytes into lines.
private final class Cutter: @unchecked Sendable {
    private let lock = NSLock(), line: @Sendable (String) -> Void
    private var held = Data()
    init(_ line: @escaping @Sendable (String) -> Void) { self.line = line }
    func add(_ d: Data) {
        lock.lock(); defer { lock.unlock() }
        held += d
        while let i = held.firstIndex(where: { $0 == 10 || $0 == 13 }) {
            if i > held.startIndex { line(String(decoding: held[held.startIndex..<i], as: UTF8.self)) }
            held = Data(held[held.index(after: i)...])
        }
    }
    func end() { lock.lock(); defer { lock.unlock() }; if !held.isEmpty { line(String(decoding: held, as: UTF8.self)) }; held = Data() }
}

/// The Macs that this app brings in, and the file that remembers them (helpers.json beside workers.json).
public final class Helpers: @unchecked Sendable {
    private let file: URL, lock = NSLock()
    private var all: [Helper] = []
    private var lines: [String: HelperLine] = [:], states: [String: HelperState] = [:], since: [String: Date] = [:]

    public init(file: URL = Assets.defaultRoot.deletingLastPathComponent().appendingPathComponent("helpers.json")) {
        self.file = file
        if let d = try? Data(contentsOf: file), let l = try? JSONDecoder().decode([Helper].self, from: d) { all = l.filter { Helper.target($0.ssh) != nil } }
    }

    /// Everybody, with the state and since when it is that.
    public var list: [(helper: Helper, state: HelperState, since: Date)] { lock.withLock { all.map { ($0, states[$0.name] ?? .off, since[$0.name] ?? Date()) } } }

    public func add(_ h: Helper) { lock.withLock { all.removeAll { $0.name == h.name }; all.append(h) }; save() }
    /// A new one by its ssh name, and the name it is known by. Two Macs may have the same short name; the same Mac again keeps the one it has,
    /// whoever signs in there from now on.
    @discardableResult public func add(ssh: String, name known: String? = nil) -> Helper {
        func host(_ s: String) -> String { (s.split(separator: "@").last.map(String.init) ?? s).lowercased() }
        let h: Helper = lock.withLock {
            if let i = all.firstIndex(where: { host($0.ssh) == host(ssh) }) { (all[i].ssh, all[i].on) = (ssh, true); return all[i] }
            let short = known ?? Helper.name(of: ssh), name = all.contains { $0.name == short } ? (2...).lazy.map { "\(short)-\($0)" }.first { n in !self.all.contains { $0.name == n } }! : short
            all.append(Helper(name: name, ssh: ssh))
            return all.last!
        }
        save()
        return h
    }
    public func forget(_ name: String) { end(name); lock.withLock { all.removeAll { $0.name == name }; states[name] = nil }; save() }

    /// Opens the lines of everybody who shall help and has none.
    public func open(pool: WorkerPool, door: UInt16, program: URL, model: URL) {
        let new: [HelperLine] = lock.withLock {
            all.filter { $0.on && lines[$0.name] == nil }.map { h in
                let l = HelperLine(h, pool: pool, door: door, program: program, model: model) { [weak self] s in self?.heard(h.name, s) }
                (lines[h.name], states[h.name], since[h.name]) = (l, .calling, Date())
                return l
            }
        }
        new.forEach { $0.start() }
    }

    /// `on` is remembered: a Mac that somebody paused stays paused when the app starts again.
    public func set(_ name: String, on: Bool) {
        lock.withLock { if let i = all.firstIndex(where: { $0.name == name }) { all[i].on = on } }
        save()
        if !on { end(name) }
    }

    /// Ends this line and lets `open` make a new one.
    public func end(_ name: String) {
        let l = lock.withLock { lines.removeValue(forKey: name) }
        l?.stop()
        lock.withLock { states[name] = .off }
    }
    public func endAll() { lock.withLock { Array(lines.keys) }.forEach(end) }

    private func heard(_ name: String, _ s: HelperState) {
        let first: Bool = lock.withLock {
            guard lines[name] != nil else { return false }
            if case .copying(let old?)? = states[name], case .copying(let new?) = s, new >= old {} else { since[name] = Date() }     // one step, however far it is
            states[name] = s
            guard s == .helping, let i = all.firstIndex(where: { $0.name == name }), !all[i].worked else { return false }
            all[i].worked = true
            return true
        }
        if first { save() }
    }

    private func save() {
        let l = lock.withLock { all }
        guard let d = try? JSONEncoder().encode(l) else { return }
        try? d.write(to: file, options: .atomic)
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }
}
