import Foundation

/// One Mac of the pool, the way a person sees it: a name, one state, what it did.
public struct Mac: Identifiable, Equatable, Sendable {
    public enum State: Equatable, Sendable {
        case working, ready, paused
        case joining(String, Double?)           // which step, and how far it is, 0...1
        case away(String), failed(String)       // it comes back by itself; it takes a person
    }
    /// this: the Mac this app runs on. helper: brought in over ssh. guest: it came by itself, with the join command. peer: this pool calls it.
    public enum Kind: Sendable { case this, helper, guest, peer }

    public var id: String, name: String, kind: Kind, state: State
    public var texts: Int, errors: Int, rate: Double
    public var ssh: String?

    public init(id: String, name: String, kind: Kind, state: State, texts: Int = 0, errors: Int = 0, rate: Double = 0, ssh: String? = nil) {
        (self.id, self.name, self.kind, self.state, self.texts, self.errors, self.rate, self.ssh) = (id, name, kind, state, texts, errors, rate, ssh)
    }

    public var helps: Bool { state == .working || state == .ready }
    /// The state in a word or two.
    public var word: String {
        switch state {
        case .working: return "working"
        case .ready: return "ready"
        case .paused: return "paused"
        case .joining(let step, let share): return step + (share.map { " \(Int($0 * 100))%" } ?? "")
        case .away: return "away"
        case .failed: return "needs you"
        }
    }
    /// Why it is not there, when it is not.
    public var why: String? {
        switch state {
        case .away(let w), .failed(let w): return w
        default: return nil
        }
    }
    /// What a person has to type for it, when that is all it takes.
    public var command: String? { why?.range(of: LineError.inTerminal).map { String(why![$0.upperBound...]) } }

    /// Everybody: this Mac first, then the ones that somebody here brought in, then who came by itself.
    /// `rate`: this Mac's own, from its engine, which counts every call; the pool counts whole requests. `waking`: this Mac gets ready, and
    /// calls the others after that.
    public static func list(name: String, rate: Double, pool: [WorkerPool.Info], helpers: [(helper: Helper, state: HelperState, since: Date)], waking: Bool = false, now: Date = Date()) -> [Mac] {
        var out: [Mac] = [], left = pool
        func take(_ id: String) -> WorkerPool.Info? { left.firstIndex { $0.id == id }.map { left.remove(at: $0) } }
        if let i = take("local") {
            // paused is what somebody asked for, so it says that, also while it checks the others' answers or helps out: its speed tells the latter
            let on = i.weight > 0, rate = on ? rate : i.textsPerSecond
            out.append(Mac(id: i.id, name: name, kind: .this, state: !on ? .paused : rate >= 1 || i.inFlight > 0 ? .working : .ready, texts: i.texts, errors: i.errors, rate: rate))
        }
        for (h, s, since) in helpers {
            let i = take("pull:" + h.name)
            var mac = Mac(id: "pull:" + h.name, name: h.name, kind: .helper, state: .paused, texts: i?.texts ?? 0, errors: i?.errors ?? 0, rate: i?.textsPerSecond ?? 0, ssh: h.ssh)
            switch s {
            case .off: mac.state = waking && h.on ? .joining("waits for \(name)", nil) : .paused
            case .calling: mac.state = .joining("calling", nil)
            case .copying(let share): mac.state = .joining(share == nil ? "sending the program" : "sending the model", share)
            case .preparing: mac.state = .joining("getting ready" + Self.time(now.timeIntervalSince(since)), nil)      // minutes, the first time
            case .helping: mac.state = i.map(Self.state) ?? .joining("getting ready", nil)
            // the pool knows better: who still asks for work is not away, whatever went wrong once, and who was cut off does not come back by itself
            case .away(let why): mac.state = i.flatMap { ($0.weight <= 0 && $0.lastError != nil) || ($0.silentFor ?? .infinity) < WorkerPool.pullAlive ? Self.state($0) : nil } ?? .away(why)
            case .failed(let why): mac.state = .failed(why)
            }
            out.append(mac)
        }
        for i in left {
            let guest = i.id.hasPrefix("pull:")
            let host = guest ? String(i.id.dropFirst("pull:".count)) : i.url.flatMap(URL.init(string:))?.host ?? i.id
            out.append(Mac(id: i.id, name: Helper.name(of: host), kind: guest ? .guest : .peer, state: state(i), texts: i.texts, errors: i.errors, rate: i.textsPerSecond))
        }
        return out
    }

    /// ", 2 min 10 s", once it is long enough to ask oneself whether anything happens at all.
    private static func time(_ s: Double) -> String { s < 5 ? "" : s < 60 ? ", \(Int(s)) s" : ", \(Int(s) / 60) min \(Int(s) % 60) s" }

    private static func state(_ i: WorkerPool.Info) -> State {
        if i.weight <= 0 { return i.lastError.map { .failed($0) } ?? .paused }
        if let s = i.silentFor, s > WorkerPool.pullAlive { return .away("it has not asked for work for \(s < 120 ? "\(Int(s)) s" : "\(Int(s / 60)) min")") }
        if i.url != nil, i.silentFor == nil, let e = i.lastError { return .away(e) }
        return i.inFlight > 0 || i.textsPerSecond >= 1 ? .working : .ready
    }

    /// The two lines at the top: how it is, and what else there is to know.
    public static func sentence(_ macs: [Mac]) -> (String, String) {
        let working = macs.filter { $0.state == .working }, there = macs.filter(\.helps)
        let first: String
        switch (working.count, there.count) {
        case (1, _): first = "\(working[0].name) is working."
        case (2..., _): first = "\(working.count) Macs are working."
        case (_, 0): first = macs.count > 1 ? "All paused." : "Paused."
        case (_, 1): first = "Ready."
        default: first = "Ready, \(there.count) Macs."
        }
        for m in macs { if case .failed(let why) = m.state { return (first, "\(m.name) needs you: \(why.components(separatedBy: ". ")[0]).") } }     // what to do stands in its row
        for m in macs { if case .joining = m.state { return (first, "\(m.name) is joining: \(m.word)…") } }
        if there.isEmpty { return (first, "Who needs vectors gets them all the same: \(macs.first?.name ?? "this Mac") helps out.") }
        let away = macs.filter { if case .away = $0.state { return true } else { return false } }
        // a guest is there as long as its join command runs, and only somebody at that Mac can start it again
        if let a = away.first(where: { $0.kind == .guest }) { return (first, "\(a.name) is away. It comes back when its join command runs again.") }
        if let a = away.first { return (first, away.count == 1 ? "\(a.name) is away and comes back by itself." : "\(away.count) Macs are away and come back by themselves.") }
        return (first, working.isEmpty ? "Waiting for texts to turn into vectors." : "Turning texts into vectors.")
    }
}

/// What each Mac has done since this app started. The pool forgets a Mac that leaves, and counts from 0 when it comes back.
public struct Done {
    private var macs: [String: (last: Int, all: Int)] = [:]
    public init() {}
    /// `now`: what the pool says. Returns everything that this Mac has done.
    public mutating func count(_ id: String, _ now: Int) -> Int {
        let was = macs[id] ?? (0, 0)
        macs[id] = (now, was.all + (now >= was.last ? now - was.last : now))
        return macs[id]!.all
    }
    public var all: Int { macs.values.reduce(0) { $0 + $1.all } }
}

/// The Macs that could be asked: those of the same person in the tailnet, by the name that ssh knows.
public enum Nearby {
    /// `status`: what `tailscale status --json` prints. `config`: the text of ~/.ssh/config.
    public static func macs(status: Data, config: String) -> [(name: String, ssh: String)] {
        guard let o = try? JSONSerialization.jsonObject(with: status) as? [String: Any], let me = (o["Self"] as? [String: Any])?["UserID"] as? Int,
              let peers = o["Peer"] as? [String: [String: Any]] else { return [] }
        let known = hosts(config)
        return peers.values.compactMap { p -> (name: String, ssh: String)? in
            guard p["OS"] as? String == "macOS", p["Online"] as? Bool == true, p["UserID"] as? Int == me, var dns = p["DNSName"] as? String else { return nil }
            if dns.hasSuffix(".") { dns.removeLast() }
            let name = Helper.name(of: dns), other = Set([dns.lowercased(), name] + (p["TailscaleIPs"] as? [String] ?? []))
            let ssh = known.first { !other.isDisjoint(with: [$0.name.lowercased(), $0.host.lowercased()]) }?.name ?? dns
            return Helper.target(ssh).map { (name, $0) }
        }.sorted { $0.name < $1.name }
    }

    /// The names in a ssh config that stand for one host, with the host behind each.
    static func hosts(_ config: String) -> [(name: String, host: String)] {
        var out: [(name: String, host: String)] = [], names: [String] = [], host: String?
        func end() { out += names.map { ($0, host ?? $0) }; (names, host) = ([], nil) }
        for line in config.split(whereSeparator: \.isNewline) {
            let w = line.split(whereSeparator: { $0 == " " || $0 == "\t" || $0 == "=" }).map(String.init)
            guard w.count > 1 else { continue }
            switch w[0].lowercased() {
            case "host": end(); names = w.dropFirst().filter { Helper.target($0) != nil }
            case "match": end()
            case "hostname": host = host ?? w[1]
            default: break
            }
        }
        end()
        return out
    }

    public static func find() async -> [(name: String, ssh: String)] {
        await Task.detached(priority: .utility) {
            guard let program = ["/usr/local/bin/tailscale", "/opt/homebrew/bin/tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale"].first(where: FileManager.default.isExecutableFile) else { return [] }
            let p = Process(), out = Pipe()
            (p.executableURL, p.arguments, p.standardOutput, p.standardError, p.standardInput) = (URL(fileURLWithPath: program), ["status", "--json"], out, FileHandle.nullDevice, FileHandle.nullDevice)
            guard (try? p.run()) != nil else { return [] }
            DispatchQueue.global().asyncAfter(deadline: .now() + 5) { if p.isRunning { p.terminate() } }
            let d = out.fileHandleForReading.readDataToEndOfFile()
            let config = (try? String(contentsOf: FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".ssh/config"), encoding: .utf8)) ?? ""
            return macs(status: d, config: config)
        }.value
    }
}
