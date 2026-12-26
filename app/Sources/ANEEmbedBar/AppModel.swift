import ANEEmbedCore
import ANEEmbedHTTP
import AppKit
import SystemConfiguration

/// The app's state: settings, the engine and server it owns, and a 1 s poll of the
/// counters (plus ANE watts when a mactop exporter is listening on :9101).
@MainActor
final class AppModel: ObservableObject {
    enum Phase: Equatable { case stopped, loading, serving(String), failed(String) }

    @Published var phase: Phase = .stopped
    @Published var stats = Stats.Snapshot()
    @Published var aneWatts: Double?
    /// The last 60 s of texts/s, one sample per second, oldest first.
    @Published var history: [Double] = Array(repeating: 0, count: 60)
    @Published var peak: Double = 0
    @Published var cpuPercent: Double?
    @Published var memoryMB: Double?
    private var sampler = ResourceSampler()
    @Published var system = SystemMonitor.Reading()
    private var monitor = SystemMonitor()

    /// Everybody in the pool, for the panel.
    @Published var macs: [Mac] = []
    /// All Macs together, texts a second and texts so far.
    @Published var rate: Double = 0
    @Published var texts = 0
    /// The row that shows more, and the question for another Mac.
    @Published var opened: String?
    @Published var asking = false
    @Published var typed = ""
    @Published var message: String?
    @Published var nearby: [(name: String, ssh: String)] = []
    @Published var showSettings = false
    @Published var copied: String?
    /// How high the panel may be on this screen.
    var room: CGFloat { (NSScreen.main?.visibleFrame.height ?? 900) - 14 }      // the screen with the open panel, not the first one
    /// This Mac's name, as in Sharing: "mini" of mini.local.
    let name = SCDynamicStoreCopyLocalHostName(nil).map { $0 as String } ?? "this Mac"
    private let helpers = Helpers()
    private var door: UInt16?
    @Published var port: Int = UserDefaults.standard.object(forKey: "port") as? Int ?? 11435 {
        didSet { UserDefaults.standard.set(port, forKey: "port") }
    }
    @Published var workers: Int = UserDefaults.standard.object(forKey: "workers") as? Int ?? 2 {
        didSet { UserDefaults.standard.set(workers, forKey: "workers") }
    }
    @Published var host: String = UserDefaults.standard.string(forKey: "host") ?? "127.0.0.1" {
        didSet { UserDefaults.standard.set(host, forKey: "host") }
    }

    /// On-screen Super Saiyan Chippy while the ANE works (click-through). Off: Settings toggle.
    @Published var saiyanPopup: Bool = UserDefaults.standard.object(forKey: "saiyanPopup") as? Bool ?? true {
        didSet { UserDefaults.standard.set(saiyanPopup, forKey: "saiyanPopup"); updatePopup() }
    }
    private let popup = SaiyanPopup()
    private var popupShown = false

    private var engine: Engine?
    private var v2Engine: Engine?
    @Published var v2Error: String?
    /// Images (0.2): the vision encoder on the ANE beside EmbeddingGemma 2, when its assets are exported.
    @Published var visionStatus: String?
    /// The one line another Mac runs to join this pool (nil: no tailscale address).
    @Published var joinCommand: String?
    private var vision: Vision?
    private var server: EmbedServer?
    private var poll: Timer?
    /// The panel is open. Closed, the model polls every 5 s (enough for the menu bar title)
    /// instead of every second, and the mascot stops animating: idle Chippy was using 14% CPU
    /// on SwiftUI redraws nobody could see.
    @Published var panelOpen = false {
        didSet { if panelOpen != oldValue { schedulePoll(); Task { await refresh() } } }
    }
    /// Held while serving: a menu bar app is otherwise eligible for App Nap, which
    /// throttles its CPU and timers and stretches every request.
    private var activity: NSObjectProtocol?

    /// `sample`: for pictures. Nothing starts, and nothing is asked.
    init(sample: Bool = false) {
        if sample { running = wanted; return }
        // their programs end with this one, also when it is not asked nicely: ssh ends when its input does
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification, object: nil, queue: .main) { [helpers] _ in helpers.endAll() }
        schedulePoll()
        if UserDefaults.standard.object(forKey: "autostart") as? Bool ?? true { start() }
    }

    /// ANE utilization from IOReport, any process (an LLM, the PM2.5 models, ...), or nil.
    var aneUtilization: Double? { system.aneUtilization }

    /// The ANE is really working, by us or anyone: embedding, or IOReport shows it busy AND moving
    /// data. Utilization alone can read 100% at idle (seen with powermetrics sampling), while an
    /// idle ANE sits at 0-4 GB/s, so bandwidth above 8 GB/s is required too.
    var superSaiyan: Bool {
        guard case .serving = phase else { return false }
        return stats.textsPerSecond >= 1 || ((aneUtilization ?? 0) >= 20 && (system.aneBandwidthGBs ?? 0) > 8)
    }

    /// Menu bar text: texts/s while embedding, else the ANE's utilization when something else
    /// keeps it busy, else just "ANE".
    var title: String {
        switch phase {
        case .serving:
            if rate >= 1 { return "\(Int(rate))/s" }
            if let u = aneUtilization, u >= 5 {
                let g = system.aneBandwidthGBs.map { " · \(Int($0.rounded())) GB/s" } ?? ""
                return "ANE \(Int(u.rounded()))%\(g)"
            }
            return "ANE"
        case .loading: return "ANE…"
        case .failed: return "ANE!"
        case .stopped: return "ANE"
        }
    }

    /// Menu bar icon: the state at a glance.
    var statusSymbol: String {
        switch phase {
        case .serving:
            if superSaiyan { return "flame.fill" }
            let busy = rate >= 1 || (aneUtilization ?? 0) >= 5
            return busy ? "cpu.fill" : "cpu"
        case .loading: return "hourglass"
        case .failed: return "exclamationmark.triangle.fill"
        case .stopped: return "moon.zzz"
        }
    }

    func start() {
        guard phase == .stopped || { if case .failed = phase { return true } else { return false } }() else { return }
        // this app opens at login and starts by itself: a number that is no port must not end it, or nobody could correct it any more
        guard let port = UInt16(exactly: port), port > 0 else {
            phase = .failed("\(self.port) is no port. Choose a number from 1 to 65535 in Settings")
            Task { await refresh() }
            return
        }
        phase = .loading
        Task { await refresh() }
        let (host, workers, asked) = (host, workers, wanted)
        Task {
            do {
                let engine: Engine
                if let existing = self.engine, existing.workerCount == workers { engine = existing }
                else { engine = try await Engine(assets: try Assets(), workers: workers) }
                let allow = host != "127.0.0.1"
                // volunteers (0.3): when somebody turned it on, also listen on this Mac's tailscale address for the join kit
                // and the work endpoints only, so other Macs can join while the embed API stays on loopback
                let server = try EmbedServer(engine: engine, host: host, port: port, allowNetwork: allow,
                                             joinHosts: self.acceptVolunteers ? EmbedServer.joinAddresses(lan: self.volunteersOnLAN) : [])
                self.joinCommand = server.joinCommand
                try await server.start()
                // EmbeddingGemma 2 beside v1 when its assets are exported, attached once it has compiled
                // for the ANE (v1 serves meanwhile): requests naming its tag go to it; everything else,
                // the pool included, stays on v1 until stored vectors are re-embedded.
                let v2Root = Assets.root(named: "embeddinggemma2-w16")
                if FileManager.default.fileExists(atPath: v2Root.appendingPathComponent("manifest.json").path) {
                    let cached = self.v2Engine
                    Task {
                        do {
                            let v2: Engine
                            if let cached { v2 = cached } else { v2 = try await Engine(assets: try Assets(root: v2Root), workers: 1) }
                            self.v2Engine = v2
                            server.addModel(v2)
                            // images for EmbeddingGemma 2 (0.2): its vision encoder on the ANE, compiled now
                            // so the first image request does not wait for it
                            if FileManager.default.fileExists(atPath: Vision.defaultRoot.appendingPathComponent("manifest.json").path) {
                                let vision = try self.vision ?? Vision()
                                self.vision = vision
                                server.attachVision(vision)
                                let layout = vision.manifest.default_layout
                                self.visionStatus = "images: compiling vision \(layout) for the ANE…"
                                _ = try await vision.model(layout)
                                self.visionStatus = "images: vision \(layout) on the ANE"
                            }
                        } catch { self.v2Error = String(describing: error) }
                    }
                }
                self.engine = engine
                self.server = server
                self.phase = .serving("http://\(host):\(port)")
                self.running = asked        // somebody may have changed the settings meanwhile
                self.door = try? await server.openDoor()
                self.openLines()
                await self.refresh()
                self.activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical], reason: "Serving embeddings on the ANE")
            } catch {
                var why = String(describing: error)
                if case EmbedError.assets(let s) = error { why = s }
                if why.hasSuffix("is used by another program") { why += ". Quit that one, or choose another port in Settings" }
                self.phase = .failed(why.prefix(1).uppercased() + why.dropFirst())
                await self.refresh()
            }
        }
    }

    func stop() {
        helpers.endAll()
        server?.stop()
        (server, door) = (nil, nil)
        if let activity { ProcessInfo.processInfo.endActivity(activity) }
        activity = nil
        phase = .stopped
        Task { await refresh() }
    }

    func restart() { stop(); start() }

    // MARK: settings that take a restart

    /// Other Macs may ask to join: the port is then open on this Mac's tailscale address, for the join kit and the work calls. Off until
    /// somebody turns it on.
    @Published var acceptVolunteers: Bool = UserDefaults.standard.bool(forKey: "acceptVolunteers") {
        didSet { UserDefaults.standard.set(acceptVolunteers, forKey: "acceptVolunteers") }
    }
    @Published var volunteersOnLAN: Bool = UserDefaults.standard.bool(forKey: "volunteersOnLAN") {
        didSet { UserDefaults.standard.set(volunteersOnLAN, forKey: "volunteersOnLAN") }
    }
    private var running = ""
    private var wanted: String { "\(host) \(port) \(workers) \(acceptVolunteers) \(acceptVolunteers && volunteersOnLAN)" }
    /// What runs is not what the settings say.
    var needsRestart: Bool { if case .serving = phase { return running != wanted } else { return false } }

    private func schedulePoll() {
        poll?.invalidate()
        // closed: every 2 s, so the on-screen popup reacts within ~2 s (was 5 s before the popup)
        poll = Timer.scheduledTimer(withTimeInterval: panelOpen || popupShown ? 1 : 2, repeats: true) { [weak self] _ in
            Task { @MainActor in await self?.refresh() }
        }
    }

    // MARK: the other Macs

    private func openLines() {
        guard let server, let door, let engine, let program = server.kitBinary else { return }
        helpers.open(pool: server.pool, door: door, program: program, model: engine.assets.root)
    }

    /// The one button of a row.
    func press(_ mac: Mac) {
        guard let pool = server?.pool else {
            // asleep: any of them wakes Chippy up, and a helper comes along. Waking up: the button says only who shall come
            if mac.kind == .helper { helpers.set(mac.name, on: mac.state == .paused) }
            start()
            Task { await refresh() }
            return
        }
        switch (mac.kind, mac.state) {
        case (.helper, .working), (.helper, .ready), (.helper, .joining): helpers.set(mac.name, on: false)
        case (.helper, _): helpers.end(mac.name); helpers.set(mac.name, on: true); try? pool.setWeight(id: mac.id, 100); openLines()
        case (_, .working), (_, .ready): try? pool.setWeight(id: mac.id, 0)
        default: try? pool.setWeight(id: mac.id, 100)
        }
        Task { await refresh() }
    }

    func takeOut(_ mac: Mac) {
        if mac.kind == .helper { helpers.forget(mac.name) } else { try? server?.pool.remove(id: mac.id) }
        opened = nil
        Task { await refresh() }
    }

    /// Opens the question, and looks which Macs could be meant.
    func ask() {
        (asking, message, typed) = (true, nil, "")
        Task {
            let here = Set(macs.flatMap { [$0.name, $0.ssh ?? ""] })
            nearby = await Nearby.find().filter { !here.contains($0.name) && !here.contains($0.ssh) && $0.name != name.lowercased() }
        }
    }

    func add() {
        let words = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        if words.hasPrefix("http://"), let pool = server?.pool {       // a Chippy that this pool shall call
            message = "Asking it…"
            Task {
                do { _ = try await pool.add(url: words, weight: 100); asking = false } catch { message = String(describing: error) }
                await refresh()
            }
            return
        }
        guard let target = Helper.target(words) else { message = "That is not a name for ssh. It looks like mini, or me@mini."; return }
        guard ![name.lowercased(), "localhost", "127.0.0.1"].contains(Helper.name(of: target)) else { message = "This Mac is in already."; return }
        let helper = helpers.add(ssh: target, name: nearby.first { $0.ssh == target }?.name)
        if macs.first(where: { $0.name == helper.name })?.helps != true { helpers.end(helper.name) }       // one that failed is called again
        asking = false
        openLines()
        Task { await refresh() }
    }

    private func refresh() async {
        if let engine { stats = engine.stats.snapshot(window: 2) }
        if let more = v2Engine?.stats.snapshot(window: 2), more.requests > 0 {
            stats.textsPerSecond += more.textsPerSecond
            stats.lastRequests = (stats.lastRequests + more.lastRequests.map { r in var r = r; r.id = -r.id; return r }).sorted { $0.at > $1.at }
        }
        server?.pool.askRemotes()
        let pool = server?.pool.list(window: 4) ?? []
        var all = Mac.list(name: name, rate: server == nil ? 0 : stats.textsPerSecond, pool: pool.isEmpty ? [asleep] : pool, helpers: helpers.list, waking: phase == .loading)
        switch phase {
        case .loading: all[0].state = .joining("waking up", nil)
        case .failed(let why): all[0].state = .failed(why)
        default: break
        }
        for i in all.indices { all[i].texts = done.count(all[i].id, all[i].texts) }
        if all != macs { macs = all }
        rate = macs.reduce(0) { $0 + $1.rate }
        texts = done.all
        history = Array((history + [rate]).suffix(60))
        peak = max(peak, rate)
        (cpuPercent, memoryMB) = sampler.sample()
        var monitor = self.monitor
        system = await monitor.read()
        self.monitor = monitor
        aneWatts = system.aneWatts
        updatePopup()
    }

    private var done = Done()

    /// Without a server this Mac is in the list all the same, paused.
    private var asleep: WorkerPool.Info { .init(id: "local", url: nil, weight: 0) }

    private func updatePopup() {
        let on = saiyanPopup && superSaiyan
        popup.update(on: on, util: aneUtilization, gbs: system.aneBandwidthGBs, textsPerSecond: stats.textsPerSecond)
        if on != popupShown { popupShown = on; schedulePoll() }   // 1 s readout while it is up
    }

    nonisolated static func readAneWatts() async -> Double? {
        guard let url = URL(string: "http://127.0.0.1:9101/metrics") else { return nil }
        var request = URLRequest(url: url)
        request.timeoutInterval = 0.5
        guard let (data, _) = try? await URLSession.shared.data(for: request) else { return nil }
        for line in String(decoding: data, as: UTF8.self).split(separator: "\n")
        where line.hasPrefix("mactop_power_watts{component=\"ane\"}") {
            return Double(line.split(separator: " ").last ?? "")
        }
        return nil
    }
}
