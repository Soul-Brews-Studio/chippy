import Foundation

/// Counters the menu bar and /health read: totals, a texts/s window, what is running
/// right now (requests in flight, workers busy) and the last few requests.
public final class Stats {
    public struct RequestLog: Codable, Identifiable {
        public var id: Int
        public var at: Date
        public var texts: Int, tokens: Int
        public var milliseconds: Double
        public init(id: Int, at: Date, texts: Int, tokens: Int, milliseconds: Double) { (self.id, self.at, self.texts, self.tokens, self.milliseconds) = (id, at, texts, tokens, milliseconds) }
    }

    public struct Snapshot: Codable {
        public var requests = 0, texts = 0, tokens = 0, slots = 0, errors = 0
        public var seconds = 0.0
        /// Summed over workers: CPU staging, Core ML predict, CPU pooling + projection.
        public var stageSeconds = 0.0, predictSeconds = 0.0, poolSeconds = 0.0, calls = 0
        public var textsPerSecond = 0.0
        public var inFlight = 0
        public var busyWorkers: [Bool] = []
        public var lastRequests: [RequestLog] = []
        public init() {}
    }

    private var totals = Snapshot()
    private var window: [(Date, Int)] = []
    private var log: [RequestLog] = []
    private let lock = NSLock()

    func begin() { lock.withLock { totals.inFlight += 1 } }

    func end() { lock.withLock { totals.inFlight -= 1 } }

    func setBusy(worker: Int, of count: Int, _ busy: Bool) {
        lock.withLock {
            if totals.busyWorkers.count != count { totals.busyWorkers = Array(repeating: false, count: count) }
            totals.busyWorkers[worker] = busy
        }
    }

    func record(texts: Int, tokens: Int, slots: Int, seconds: Double) {
        lock.withLock {
            totals.requests += 1; totals.texts += texts; totals.tokens += tokens
            totals.slots += slots; totals.seconds += seconds
            window.append((Date(), texts))
            log.append(RequestLog(id: totals.requests, at: Date(), texts: texts, tokens: tokens, milliseconds: seconds * 1000))
            if log.count > 8 { log.removeFirst(log.count - 8) }
        }
    }

    func recordCall(stage: Double, predict: Double, pool: Double) {
        lock.withLock {
            totals.stageSeconds += stage; totals.predictSeconds += predict
            totals.poolSeconds += pool; totals.calls += 1
        }
    }

    public func recordError() { lock.withLock { totals.errors += 1 } }

    public func resetForBench() { reset() }

    func reset() {
        lock.withLock {
            let busy = totals.busyWorkers
            totals = Snapshot(); totals.busyWorkers = busy
            window = []; log = []
        }
    }

    /// The speed is the mean over the last `seconds`, or over two of the last calls when those take longer: they count when they end, and
    /// a shorter look would see now nothing, now all of one. Never over more than 10 s.
    public func snapshot(window seconds: TimeInterval = 10) -> Snapshot {
        lock.withLock {
            let now = Date(), slowest = log.suffix(3).map(\.milliseconds).max() ?? 0, span = min(10, max(seconds, slowest / 500))
            window.removeAll { now.timeIntervalSince($0.0) > 10 }
            var s = totals
            s.textsPerSecond = Double(window.reduce(0) { now.timeIntervalSince($1.0) <= span ? $0 + $1.1 : $0 }) / span
            s.lastRequests = log.reversed()
            return s
        }
    }
}
