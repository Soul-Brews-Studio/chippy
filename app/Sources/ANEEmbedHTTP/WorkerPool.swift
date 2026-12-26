import ANEEmbedCore
import Foundation
import Security

/// What the pool needs of this Mac's engine.
public protocol PoolEngine: AnyObject {
    var identity: String { get }          // the vector space: only workers with the same one take part
    var model: String { get }
    var dimensions: Int { get }
    var workerCount: Int { get }
    func embed(_ texts: [String]) async throws -> [[Float]]
}

extension Engine: PoolEngine {
    public var identity: String { assets.manifest.vector_space_identity }
    public var model: String { assets.manifest.model_tag }
    public var dimensions: Int { assets.manifest.output_dim ?? assets.manifest.hidden }
}

/// The embed workers this server spreads requests over: always "local" (this Mac's
/// engine) plus any remote /api/embed services added through /api/workers.
///
/// Work stealing: a cluster request is cut into chunks of `chunkSize` texts in one shared queue,
/// and every worker (local pumps, remote pumps, volunteers claiming) takes the next chunk when it is
/// free, so a faster Mac simply does more. A chunk that fails or times out goes back to the front of
/// the queue; after `maxTries` this Mac does it. Weight only says whether a worker takes part (> 0). A remote
/// gets texts only while its /health names the same vector_space_identity as the local
/// engine, so vectors from different models can never be mixed.
///
/// Weight 0 pauses a worker. When everybody is paused or gone, this Mac does the work all the same: a request never waits for nobody.
public final class WorkerPool {
    public struct Info: Codable, Equatable {
        public var id: String
        public var url: String?
        public var weight: Double
        public var texts = 0, requests = 0, errors = 0, inFlight = 0
        public var textsPerSecond = 0.0
        public var lastError: String?
        /// A volunteer: the seconds since it last asked for work. Past `pullAlive` it counts as away.
        public var silentFor: Double?

        public init(id: String, url: String?, weight: Double) { (self.id, self.url, self.weight) = (id, url, weight) }
    }

    final class Member {
        var info: Info
        var window: [(Date, Int)] = []
        /// Volunteers (pull workers, url "pull:<name>"): chunks they hold, last claim.
        var held: [String: PullJob] = [:]
        var lastSeen = Date.distantPast
        var badResults = 0
        /// A remote: it answered and makes the same vectors, and has not failed since. When it was asked last.
        var up = false, asked = Date.distantPast
        init(_ info: Info) { self.info = info }
        var isPull: Bool { info.url?.hasPrefix("pull:") ?? false }
        var isRemote: Bool { info.url != nil && !isPull }
    }

    /// One chunk of a request; whoever finishes it (or gives up on it) resumes the continuation.
    struct PullJob {
        let id: String
        let texts: [String]
        let continuation: CheckedContinuation<[[Float]], Error>
        var tries = 0
    }

    public static let hopHeader = "X-ANE-Embed-Hop"
    /// A volunteer that has not claimed work for this long gets no new parts.
    static let pullAlive: TimeInterval = 30
    /// A chunk a volunteer has not answered in this long goes back to the queue.
    static let pullTimeout: TimeInterval = 60
    /// A remote is asked again after this long who it is, while there is work or somebody looks.
    static let askAgain: TimeInterval = 15
    /// Texts per chunk of a cluster request, and how often one chunk may fail before this Mac does it.
    public static var chunkSize = 32
    static let maxTries = 3
    /// Most chunks this Mac's engine takes in one go (8 x 32 = 256 texts, about one full request).
    static let localTake = 8
    /// The shared queue, and how many pump tasks each local/remote worker has running on it.
    private var shared: [PullJob] = []
    private var pumping: [ObjectIdentifier: Int] = [:]
    let engine: any PoolEngine
    let file: URL
    /// The secret a volunteer shows to claim work (join.json beside workers.json, made once).
    public let joinToken: String
    var joinFile: URL { Self.joinFile(file) }
    private static func joinFile(_ file: URL) -> URL { file.deletingLastPathComponent().appendingPathComponent("join.json") }
    /// Macs that somebody here asked to help, over ssh: each has a key of its own, which ends with its line.
    private var keys: [String: String] = [:]
    /// Volunteers that somebody took out. Without this they were back with their next claim, a moment later.
    private var out: Set<String> = []
    private var members: [Member]
    private let lock = NSLock()

    public init(engine: any PoolEngine, file: URL = Assets.defaultRoot.deletingLastPathComponent().appendingPathComponent("workers.json")) {
        self.engine = engine
        self.file = file
        var saved: [Info] = []
        if let data = try? Data(contentsOf: file), let list = try? JSONDecoder().decode([Info].self, from: data) { saved = list }
        let local = saved.first { $0.id == "local" } ?? Info(id: "local", url: nil, weight: 100)
        members = [Member(Info(id: "local", url: nil, weight: local.weight))] +
                  saved.filter { $0.id != "local" && !($0.url ?? "").hasPrefix("pull:") }
                       .map { Member(Info(id: $0.id, url: $0.url, weight: $0.weight)) }
        let joinFile = Self.joinFile(file)
        if let data = try? Data(contentsOf: joinFile), let saved = try? JSONDecoder().decode([String: String].self, from: data),
           let token = saved["token"], !token.isEmpty {
            joinToken = token
        } else {
            joinToken = Self.secret()
            if let data = try? JSONEncoder().encode(["token": joinToken]) {
                try? data.write(to: joinFile, options: .atomic)
                try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: joinFile.path)
            }
        }
    }

    private static func secret() -> String {
        var bytes = [UInt8](repeating: 0, count: 18)
        _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        return Data(bytes).base64EncodedString().replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "+", with: "-")
    }

    /// Everybody in the pool, this Mac first. The rate is the mean over the last `window` seconds, 10 at most.
    public func list(window: TimeInterval = 10) -> [Info] {
        lock.withLock {
            let now = Date(), span = min(max(window, 1), 10)
            return members.map { m in
                m.window.removeAll { now.timeIntervalSince($0.0) > 10 }
                var info = m.info
                info.textsPerSecond = Double(m.window.reduce(0) { now.timeIntervalSince($1.0) <= span ? $0 + $1.1 : $0 }) / span
                if m.isPull { info.silentFor = now.timeIntervalSince(m.lastSeen) }
                return info
            }
        }
    }

    /// Takes part now: not paused, and there. A volunteer has asked for work lately, a remote has answered. Call with the lock held.
    private func active(_ m: Member, _ now: Date) -> Bool {
        m.info.weight > 0 && (m.isPull ? now.timeIntervalSince(m.lastSeen) < Self.pullAlive : m.up || !m.isRemote)
    }
    /// This Mac works when it is not paused, and also when nobody else is there. Call with the lock held.
    private func localWorks(_ now: Date) -> Bool { members[0].info.weight > 0 || !members.dropFirst().contains { active($0, now) } }

    // MARK: who may take part

    /// The key for a Mac that is asked to help. It opens the work calls for that name only, until `dismiss`.
    public func admit(_ name: String) -> String {
        let key = Self.secret()
        lock.withLock { keys[Self.clean(name)] = key; out.remove(Self.clean(name)) }
        return key
    }

    /// The line with this key has ended: so does the key, and what that Mac still held goes back to the others at once. When a newer
    /// line has taken its place, nothing happens.
    public func dismiss(_ name: String, key: String) {
        let id = "pull:" + Self.clean(name)
        let held: [PullJob] = lock.withLock {
            guard keys[Self.clean(name)] == key else { return [] }
            keys[Self.clean(name)] = nil
            guard let i = members.firstIndex(where: { $0.info.id == id }) else { return [] }
            let m = members.remove(at: i)
            defer { m.held = [:] }
            return Array(m.held.values)
        }
        held.forEach(requeue)
        startPumps()
    }

    /// Does this token open the work calls for that name? A name with a key of its own takes nothing else.
    func admits(token: String?, name: String?) -> Bool {
        guard let token, let name = name.map(Self.clean), !name.isEmpty else { return false }
        return lock.withLock { keys[name].map { $0 == token } ?? (token == joinToken) }
    }

    static func clean(_ name: String) -> String { String(name.filter { $0.isASCII && ($0.isLetter || $0.isNumber || "-_.".contains($0)) }.prefix(40)) }

    /// Add or re-weight a remote after checking it serves the same vector space.
    public func add(url raw: String, weight: Double) async throws -> Info {
        guard let url = URL(string: raw.hasSuffix("/") ? String(raw.dropLast()) : raw),
              url.scheme == "http" || url.scheme == "https", url.host != nil else { throw HTTPError(400, "url must be http(s)://host:port") }
        guard weight > 0 else { throw HTTPError(400, "weight must be > 0") }
        let theirs: String?
        do { theirs = try await Self.identity(of: url) } catch { throw HTTPError(502, "\(url.absoluteString) did not answer /health: \(error.localizedDescription)") }
        let ours = engine.identity
        guard theirs == ours else {
            throw HTTPError(409, "refused: \(url.absoluteString) serves \(theirs ?? "an unknown vector space"), this pool serves \(ours)")
        }
        let id = url.absoluteString
        let info: Info = lock.withLock {
            let m = members.first { $0.info.id == id } ?? Member(Info(id: id, url: id, weight: weight))
            if !members.contains(where: { $0 === m }) { members.append(m) }
            (m.info.weight, m.info.lastError, m.up, m.asked) = (weight, nil, true, Date())
            return m.info
        }
        save()
        return info
    }

    private static func identity(of url: URL) async throws -> String? {
        var request = URLRequest(url: url.appendingPathComponent("health"))
        request.timeoutInterval = 5
        let (data, _) = try await URLSession.shared.data(for: request)
        return findIdentity(in: try? JSONSerialization.jsonObject(with: data))
    }

    /// Asks the remotes who they are, each once in a while. One that is switched off, or makes other vectors by now, gets no texts until it
    /// answers right.
    public func askRemotes() {
        let some = lock.withLock { () -> [Member] in
            let now = Date(), some = members.filter { $0.isRemote && $0.info.weight > 0 && now.timeIntervalSince($0.asked) > Self.askAgain }
            some.forEach { $0.asked = now }
            return some
        }
        for m in some {
            Task {
                let (theirs, answered): (String?, Bool)
                do {
                    guard let url = URL(string: m.info.url ?? "") else { throw URLError(.badURL) }       // somebody may write in workers.json
                    (theirs, answered) = (try await Self.identity(of: url), true)
                } catch { (theirs, answered) = (nil, false) }
                lock.withLock {
                    m.up = theirs == engine.identity
                    m.info.lastError = m.up ? nil : answered ? "it makes other vectors by now" : "it does not answer"
                }
                startPumps()
            }
        }
    }

    /// 0 pauses a worker: it ends what it holds and gets nothing new. More than 0 lets it go on; one that was cut off for wrong
    /// answers gets a new chance by that.
    public func setWeight(id: String, _ weight: Double) throws {
        guard weight >= 0, weight.isFinite else { throw HTTPError(400, "weight must be 0 or more") }
        try lock.withLock {
            guard let m = members.first(where: { $0.info.id == id }) else { throw HTTPError(404, "no worker \(id)") }
            if weight > 0, m.badResults > 0 { (m.badResults, m.info.lastError) = (0, nil) }
            m.info.weight = weight
        }
        save()
        startPumps()
    }

    /// Take a worker out of the pool. A volunteer stays out until this server starts again, or until it is asked in with `admit`.
    public func remove(id: String) throws {
        guard id != "local" else { throw HTTPError(400, "the local worker cannot be removed; set its weight to 0 instead") }
        let held: [PullJob]? = lock.withLock {
            guard let i = members.firstIndex(where: { $0.info.id == id }) else { return nil }
            let m = members.remove(at: i)
            if m.isPull { out.insert(String(id.dropFirst("pull:".count))) }
            defer { m.held = [:] }
            return Array(m.held.values)
        }
        guard let held else { throw HTTPError(404, "no worker \(id)") }
        held.forEach(requeue)
        save()
        startPumps()
    }

    /// Ordered vectors for `texts`. `hop` (solo, or forwarded by another pool) stays local.
    public func embed(_ texts: [String], hop: Bool) async throws -> [[Float]] {
        if !hop { askRemotes() }
        let now = Date()
        let (active, local) = lock.withLock { (members.filter { self.active($0, now) }, members[0]) }
        if hop || active.allSatisfy({ $0 === local }) || (texts.count < 2 && active.first === local) { return try await run(texts, on: local) }
        // somebody may leave while chunks wait: look again now and then who can take them
        let watch = Task { while !Task.isCancelled { try? await Task.sleep(nanoseconds: 5_000_000_000); self.askRemotes(); self.startPumps() } }
        defer { watch.cancel() }
        // A call of the Neural Engine has room for a fixed number of tokens and costs the same however few are in it: texts of one length
        // share a chunk. The longest go first, so that nobody waits for a long one at the end.
        let size = max(1, Self.chunkSize), length = texts.map(\.utf8.count)
        let order = texts.indices.sorted { length[$0] > length[$1] }
        var out = [[Float]](repeating: [], count: texts.count)
        try await withThrowingTaskGroup(of: (ArraySlice<Int>, [[Float]]).self) { group in
            for start in stride(from: 0, to: order.count, by: size) {
                let rows = order[start..<min(start + size, order.count)]
                group.addTask { (rows, try await self.enqueue(rows.map { texts[$0] })) }
            }
            for try await (rows, vectors) in group { for (row, vector) in zip(rows, vectors) { out[row] = vector } }
        }
        return out
    }

    /// Put one chunk on the shared queue and wait until some worker has embedded it.
    private func enqueue(_ texts: [String]) async throws -> [[Float]] {
        try await withCheckedThrowingContinuation { continuation in
            lock.withLock { shared.append(PullJob(id: UUID().uuidString, texts: texts, continuation: continuation)) }
            startPumps()
        }
    }

    /// A chunk that failed: back to the front of the queue. After `maxTries` this Mac has the last word: a request fails only when its own
    /// engine cannot do it.
    private func requeue(_ job: PullJob) {
        var next = job
        next.tries += 1
        if next.tries >= Self.maxTries {
            let local = lock.withLock { members[0] }
            Task { do { job.continuation.resume(returning: try await self.run(job.texts, on: local)) } catch { job.continuation.resume(throwing: error) } }
        } else { lock.withLock { shared.insert(next, at: 0) } }
        startPumps()        // also for the chunks that still wait: whoever failed has stopped taking them
    }

    /// Make sure every local/remote worker with weight > 0 has its pump tasks running on the queue
    /// (local: one per engine worker plus one, so the ANE stays busy between chunks; a remote: two).
    private func startPumps() {
        let start: [Member] = lock.withLock {
            guard !shared.isEmpty else { return [] }
            var list: [Member] = []
            let now = Date(), here = localWorks(now)
            for m in members where !m.isPull && (m.info.url == nil ? here : active(m, now)) {
                let want = m.info.url == nil ? engine.workerCount + 1 : 2
                let have = pumping[ObjectIdentifier(m)] ?? 0
                if have < want {
                    pumping[ObjectIdentifier(m)] = want
                    list += Array(repeating: m, count: want - have)
                }
            }
            return list
        }
        for m in start { Task { await self.pump(m) } }
    }

    /// Take the next chunk(s), embed them on `member`, repeat until the queue is empty. This Mac takes
    /// several chunks at once while the queue is long (half an even share per taker, up to `localTake`), so its ANE
    /// packs a full batch; a remote takes one. A failure puts the chunks back and ends this pump (a
    /// broken remote must not eat the queue).
    private func pump(_ member: Member) async {
        let local = member.info.url == nil
        while true {
            let jobs: [PullJob] = lock.withLock {
                guard local ? localWorks(Date()) : active(member, Date()), !shared.isEmpty else {
                    pumping[ObjectIdentifier(member)] = max(0, (pumping[ObjectIdentifier(member)] ?? 1) - 1)
                    return []
                }
                var n = 1
                if local {
                    let now = Date()
                    // guided self-scheduling: half of an even share per taker, so the share shrinks as
                    // the queue drains and nobody is left holding a long tail
                    let remotes = members.dropFirst().filter { active($0, now) }.count
                    n = min(Self.localTake, max(1, shared.count / (2 * (engine.workerCount + 1 + remotes))))
                }
                let taken = Array(shared.prefix(n))
                shared.removeFirst(taken.count)
                return taken
            }
            if jobs.isEmpty { return }
            do {
                let vectors = try await run(jobs.flatMap(\.texts), on: member)
                var at = 0
                for job in jobs {
                    job.continuation.resume(returning: Array(vectors[at..<at + job.texts.count]))
                    at += job.texts.count
                }
            } catch {
                lock.withLock { pumping[ObjectIdentifier(member)] = max(0, (pumping[ObjectIdentifier(member)] ?? 1) - 1) }
                jobs.forEach(requeue)
                return
            }
        }
    }

    private func run(_ texts: [String], on member: Member) async throws -> [[Float]] {
        lock.withLock { member.info.inFlight += 1 }
        defer { lock.withLock { member.info.inFlight -= 1 } }
        do {
            let vectors: [[Float]]
            if member.info.url == nil { vectors = try await engine.embed(texts) }
            else { vectors = try await remote(texts, url: member.info.url!) }
            lock.withLock {
                member.info.texts += texts.count; member.info.requests += 1; member.info.lastError = nil
                member.window.append((Date(), texts.count))
            }
            return vectors
        } catch {
            lock.withLock {
                member.info.errors += 1
                member.info.lastError = error is URLError ? "it does not answer" : String(describing: error)
                member.up = false
            }
            throw error
        }
    }

    private func remote(_ texts: [String], url: String) async throws -> [[Float]] {
        var request = URLRequest(url: URL(string: url + "/api/embed")!)
        request.httpMethod = "POST"
        request.timeoutInterval = Self.pullTimeout
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("1", forHTTPHeaderField: Self.hopHeader)
        request.httpBody = try JSONSerialization.data(withJSONObject: ["model": engine.model, "input": texts])
        let (data, response) = try await URLSession.shared.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = object["embeddings"] as? [[NSNumber]], rows.count == texts.count
        else { throw HTTPError(502, "\(url) returned no or wrong embeddings") }
        return rows.map { $0.map(\.floatValue) }
    }

    // MARK: volunteers: they pull work, so a Mac behind any router can join

    /// A volunteer asks for work (long poll, up to `wait` seconds). It is registered on its first claim,
    /// after its vector space is checked against this pool's.
    public func claim(worker name: String, identity: String, wait: TimeInterval = 20) async throws -> (id: String, texts: [String])? {
        let ours = engine.identity
        guard identity == ours else { throw HTTPError(409, "refused: you serve \(identity), this pool serves \(ours)") }
        let clean = Self.clean(name)
        guard !clean.isEmpty else { throw HTTPError(400, "worker name is required (letters, digits, - _ .)") }
        let id = "pull:" + clean
        let member: Member = try lock.withLock {
            if out.contains(clean) { throw HTTPError(403, "\(clean) was taken out of this pool") }
            if let m = members.first(where: { $0.info.id == id }) { m.lastSeen = Date(); return m }
            let m = Member(Info(id: id, url: id, weight: 50))
            m.lastSeen = Date()
            members.append(m)
            return m
        }
        if lock.withLock({ member.badResults >= 3 }) { throw HTTPError(403, "this worker sent 3 bad answers and gets no more work") }
        let deadline = Date().addingTimeInterval(wait)
        while Date() < deadline {
            let job: PullJob? = lock.withLock {
                guard members.contains(where: { $0 === member }) else { return nil }   // taken out, or its line ended, while it waited
                member.lastSeen = Date()
                guard member.info.weight > 0, !shared.isEmpty else { return nil }
                let job = shared.removeFirst()
                member.held[job.id] = job
                member.info.inFlight += 1
                return job
            }
            if let job {
                let timeout = Self.pullTimeout
                Task { [weak self] in
                    try? await Task.sleep(nanoseconds: UInt64(timeout * 1e9))
                    guard let self else { return }
                    let late: PullJob? = self.lock.withLock {
                        guard let j = member.held.removeValue(forKey: job.id) else { return nil }
                        member.info.inFlight -= 1; member.info.errors += 1
                        member.info.lastError = "did not answer in \(Int(timeout)) s"
                        return j
                    }
                    if let late { self.requeue(late) }
                }
                return (job.id, job.texts)
            }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        return nil
    }

    /// A volunteer's answer. Shape and unit length are checked now; the spot check (one text of the chunk
    /// embedded here must match, cosine >= 0.995) runs after the volunteer has its reply, so it
    /// never waits on this Mac's busy ANE. Nobody sees the vectors before the spot check passes; a
    /// failed chunk goes back to the queue. Three bad answers and the volunteer gets no more work.
    public func deliver(worker name: String, id: String, vectors: [[Float]]) async throws {
        let mid = "pull:" + Self.clean(name)
        let found: (Member, PullJob)? = lock.withLock {
            guard let m = members.first(where: { $0.info.id == mid }), let job = m.held.removeValue(forKey: id) else { return nil }
            m.lastSeen = Date()
            m.info.inFlight -= 1
            return (m, job)
        }
        guard let (member, job) = found else { throw HTTPError(410, "no part \(id) for \(mid) (already timed out?)") }
        let dim = engine.dimensions
        if vectors.count != job.texts.count || vectors.contains(where: { $0.count != dim }) {
            throw reject(member, job, "wrong shape")
        }
        if vectors.contains(where: { v in let n = v.reduce(0) { $0 + $1 * $1 }; return !n.isFinite || abs(n - 1) > 0.01 }) {
            throw reject(member, job, "not unit vectors")
        }
        let first = lock.withLock { () -> Bool in
            unchecked.append((member, job, vectors, Int.random(in: job.texts.indices)))
            defer { checking = true }
            return !checking
        }
        if first { Task { await check() } }
    }

    /// The spot checks, all that wait at once: one text costs a whole call of this Mac's ANE, twenty cost hardly more.
    private var unchecked: [(member: Member, job: PullJob, vectors: [[Float]], row: Int)] = []
    private var checking = false
    private func check() async {
        while true {
            let some = lock.withLock { () -> [(member: Member, job: PullJob, vectors: [[Float]], row: Int)] in
                defer { unchecked = [] }
                checking = !unchecked.isEmpty
                return unchecked
            }
            if some.isEmpty { return }
            let mine = try? await engine.embed(some.map { $0.job.texts[$0.row] })
            for (i, c) in some.enumerated() {
                let cos = mine.map { zip($0[i], c.vectors[c.row]).reduce(0) { $0 + $1.0 * $1.1 } } ?? 1
                if cos < 0.995 { _ = reject(c.member, c.job, String(format: "spot check failed (cosine %.4f)", cos)); continue }
                lock.withLock {
                    c.member.info.texts += c.job.texts.count; c.member.info.requests += 1; c.member.info.lastError = nil
                    c.member.window.append((Date(), c.job.texts.count))
                }
                c.job.continuation.resume(returning: c.vectors)
            }
        }
    }

    /// Count a bad answer against a volunteer, put its chunk back on the queue, return the error for it.
    private func reject(_ member: Member, _ job: PullJob, _ problem: String) -> HTTPError {
        let off = lock.withLock { () -> Bool in
            member.badResults += 1
            member.info.errors += 1; member.info.lastError = problem
            if member.badResults >= 3 { member.info.weight = 0 }
            return member.badResults >= 3
        }
        requeue(job)
        return HTTPError(422, "\(problem)\(off ? "; this worker gets no more work" : "")")
    }

    private func save() {
        let infos = lock.withLock { members.filter { !$0.isPull }.map { Info(id: $0.info.id, url: $0.info.url, weight: $0.info.weight) } }
        if let data = try? JSONEncoder().encode(infos) { try? data.write(to: file, options: .atomic) }
    }

    /// The first "vector_space_identity" anywhere in a /health document (the Swift
    /// service puts it at the top, the Python service under its model's metadata).
    static func findIdentity(in value: Any?) -> String? {
        if let dict = value as? [String: Any] {
            if let id = dict["vector_space_identity"] as? String { return id }
            for (_, v) in dict { if let id = findIdentity(in: v) { return id } }
        } else if let list = value as? [Any] {
            for v in list { if let id = findIdentity(in: v) { return id } }
        }
        return nil
    }
}
