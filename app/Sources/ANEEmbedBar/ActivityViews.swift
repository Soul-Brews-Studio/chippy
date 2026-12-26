import ANEEmbedCore
import SwiftUI

/// This Mac (CPU, memory, GPU, Neural Engine) on one row; this app's own share below it.
struct ResourcesView: View {
    let system: SystemMonitor.Reading
    let appCPU: Double?
    let appMemoryMB: Double?

    var body: some View {
        Card(title: "This Mac") {
            HStack(spacing: 0) {
                gauge("cpu", Theme.sky, pct(system.cpuPercent), "CPU", watts(system.cpuWatts), fraction: (system.cpuPercent ?? 0) / 100)
                gauge("memorychip", Theme.peach, system.ramUsedGB.map { String(format: "%.0f GB", $0) } ?? "–", "memory", String(format: "of %.0f GB", system.ramTotalGB),
                      fraction: (system.ramUsedGB ?? 0) / system.ramTotalGB)
                gauge("square.grid.3x3.fill", Theme.lemon, pct(system.gpuPercent), "GPU", watts(system.gpuWatts), fraction: (system.gpuPercent ?? 0) / 100)
                gauge("brain", Theme.mint, pct(system.aneUtilization), "ANE", system.aneBandwidthGBs.map { String(format: "%.0f GB/s", $0) } ?? "", fraction: (system.aneUtilization ?? 0) / 100)
            }
            Text("Chippy itself: \(pct(appCPU)) CPU, \(appMemoryMB.map { $0 >= 1024 ? String(format: "%.1f GB", $0 / 1024) : String(format: "%.0f MB", $0) } ?? "–") of memory")
                .font(Type.small).monospacedDigit().foregroundStyle(Theme.muted)
        }
    }

    private func pct(_ v: Double?) -> String { v.map { String(format: "%.0f%%", $0) } ?? "–" }
    private func watts(_ w: Double?) -> String { w.map { String(format: "%.1f W", $0) } ?? "" }

    private func gauge(_ symbol: String, _ tint: Color, _ value: String, _ name: String, _ more: String, fraction: Double) -> some View {
        VStack(spacing: 3) {
            ZStack {
                Ring(fraction: fraction, tint: tint).scaleEffect(1.7)
                Image(systemName: symbol).font(.system(size: 13, weight: .semibold)).foregroundStyle(tint)
            }
            .frame(height: 42)
            Text(value).font(Type.strong).foregroundStyle(Theme.text)
            Text(name).font(Type.small).foregroundStyle(Theme.soft)
            if !more.isEmpty { Text(more).font(Type.small).foregroundStyle(Theme.muted) }
        }
        .monospacedDigit().lineLimit(1)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }
}

/// What came last, newest first: when, how many texts, how long it took here.
struct RecentRequestsView: View {
    let requests: [Stats.RequestLog]

    var body: some View {
        Card(title: "Latest work here") {
            if requests.isEmpty { Text("Nothing yet.").font(Type.small).foregroundStyle(Theme.muted) }
            VStack(spacing: 6) {
                ForEach(requests) { r in
                    HStack(spacing: 8) {
                        Text(r.at, format: .dateTime.hour().minute().second()).foregroundStyle(Theme.muted)
                        Text("\(r.texts) \(r.texts == 1 ? "text" : "texts")").foregroundStyle(Theme.soft)
                        Spacer(minLength: 0)
                        Text(r.milliseconds >= 1000 ? String(format: "%.1f s", r.milliseconds / 1000) : String(format: "%.0f ms", r.milliseconds)).foregroundStyle(Theme.soft)
                    }
                }
            }
            .font(Type.small).monospacedDigit()
        }
    }
}
