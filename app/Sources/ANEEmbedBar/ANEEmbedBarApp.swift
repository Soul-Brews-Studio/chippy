import AppKit
import ANEEmbedHTTP
import Charts
import SwiftUI

@main
enum Main {
    @MainActor static func main() {
        let a = CommandLine.arguments
        if let i = a.firstIndex(of: "--snapshot"), a.count > i + 1 { return Snapshot.run(a[i + 1]) }
        ANEEmbedBarApp.main()
    }
}

/// Menu bar app: serves embeddinggemma:ane-w8a16 on the ANE at /api/embed and shows
/// what it is doing. No Dock icon (accessory app).
struct ANEEmbedBarApp: App {
    @StateObject private var model = AppModel()

    init() { NSApplication.shared.setActivationPolicy(.accessory) }

    var body: some Scene {
        MenuBarExtra {
            StatusView(model: model)
                .onAppear { model.panelOpen = true }
                .onDisappear { model.panelOpen = false }
        } label: {
            Label(model.title, systemImage: model.statusSymbol).labelStyle(.titleAndIcon).monospacedDigit()
        }
        .menuBarExtraStyle(.window)
    }
}

extension AppModel {
    var isBusy: Bool { if case .serving = phase { return rate >= 1 } else { return false } }

    var mood: Mascot.Mood {
        switch phase {
        case .serving: return isBusy ? .busy : .idle
        case .loading: return .loading
        case .failed: return .failed
        case .stopped: return .asleep
        }
    }

    /// How it is, and what else there is to know.
    var words: (String, String) {
        switch phase {
        case .serving: return Mac.sentence(macs)
        case .loading: return ("Waking up…", "The Neural Engine gets the model ready.")
        case .failed(let why): return ("Chippy could not start.", why.hasSuffix(".") ? why : why + ".")
        case .stopped: return ("Asleep.", "Nobody gets vectors until you wake it up.")
        }
    }
}

/// The panel under the sign in the menu bar. From the top: how it is, the Macs that work together, how fast, this Mac, what came last.
struct StatusView: View {
    @ObservedObject var model: AppModel
    var still = false
    @State private var height: CGFloat = 0

    var body: some View {
        Group {
            if height > model.room {        // more than the screen holds: only then it scrolls
                ScrollView(.vertical, showsIndicators: false) { measured }.frame(height: model.room)
            } else { measured }
        }
        .frame(width: Size.panel)
        .background(LinearGradient(colors: [Color(red: 0.09, green: 0.11, blue: 0.16), Color(red: 0.06, green: 0.07, blue: 0.10)],
                                   startPoint: .top, endPoint: .bottom))
        .preferredColorScheme(.dark)
        .tint(Theme.mint)
    }

    private var measured: some View {
        content.fixedSize(horizontal: false, vertical: true).onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: Size.gap) {
            header
            MacsCard(model: model)
            speed
            ResourcesView(system: model.system, appCPU: model.cpuPercent, appMemoryMB: model.memoryMB)
            RecentRequestsView(requests: Array(model.stats.lastRequests.prefix(3)))
            if model.showSettings { SettingsCard(model: model) }
            footer
        }
        .padding(Size.pad)
    }

    private var header: some View {
        let words = model.words
        return HStack(spacing: 14) {
            Mascot(mood: model.mood, size: 74, animating: model.panelOpen && !still, superSaiyan: model.superSaiyan)
            VStack(alignment: .leading, spacing: 4) {
                Text(words.0).font(Type.title).foregroundStyle(Theme.text)
                Text(words.1).font(Type.body).foregroundStyle(Theme.muted)
            }
            .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
    }

    private var speed: some View {
        Card {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("\(Int(model.rate.rounded()))").font(Type.number).monospacedDigit().foregroundStyle(Theme.text)
                    .contentTransition(.numericText()).animation(.snappy, value: model.rate)
                Text("texts a second").font(Type.body).foregroundStyle(Theme.muted)
                Spacer(minLength: 0)
                Text("best \(Int(model.peak))").font(Type.small).monospacedDigit().foregroundStyle(Theme.muted)
            }
            Chart(Array(model.history.enumerated()), id: \.offset) { point in
                AreaMark(x: .value("s", point.offset), y: .value("texts/s", point.element))
                    .interpolationMethod(.monotone)
                    .foregroundStyle(LinearGradient(colors: [Theme.mint.opacity(0.55), Theme.mint.opacity(0.02)], startPoint: .top, endPoint: .bottom))
                LineMark(x: .value("s", point.offset), y: .value("texts/s", point.element))
                    .interpolationMethod(.monotone)
                    .foregroundStyle(Theme.mint)
                    .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round))
            }
            .chartXAxis(.hidden).chartYAxis(.hidden)
            .chartYScale(domain: 0...max(10, model.history.max() ?? 0))
            .frame(height: 56)
            HStack {
                Text("a minute ago")
                Spacer()
                Text("\(model.texts.formatted()) texts so far").monospacedDigit()
                Spacer()
                Text("now")
            }
            .font(Type.small).foregroundStyle(Theme.muted)
        }
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                switch model.phase {
                case .serving:
                    Button { model.stop() } label: { Label("Sleep", systemImage: "moon.zzz.fill") }.buttonStyle(Press())
                        .help("Ends the service here and the help of the other Macs")
                case .loading: Button {} label: { Label("Waking up…", systemImage: "hourglass") }.buttonStyle(Press()).disabled(true)
                case .stopped, .failed: Button { model.start() } label: { Label("Wake up", systemImage: "sun.max.fill") }.buttonStyle(Press(kind: .primary))
                }
                Button { model.showSettings.toggle() } label: { Label("Settings", systemImage: "slider.horizontal.3") }.buttonStyle(Press())
            }
            HStack {
                Text("Chippy " + (still ? "26.12.26" : Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "")).font(Type.small).foregroundStyle(Theme.muted)
                Spacer()
                Button("Quit") { NSApplication.shared.terminate(nil) }.buttonStyle(Press(kind: .quiet, height: 28, wide: false))
            }
        }
    }
}

struct SettingsCard: View {
    @ObservedObject var model: AppModel

    var body: some View {
        Card(title: "Settings") {
            Toggle("Show Chippy on the screen while it works", isOn: $model.saiyanPopup)
            HStack {
                Text("Jobs at once on this Mac")
                Spacer()
                Stepper("\(model.workers)", value: $model.workers, in: 1...4).monospacedDigit()
            }
            HStack {
                Text("Port")
                Spacer()
                TextField("11435", value: $model.port, format: .number.grouping(.never)).textFieldStyle(.roundedBorder).multilineTextAlignment(.trailing).frame(width: 80)
            }
            if model.host != "127.0.0.1" {
                HStack {
                    Text("Open at")
                    Spacer()
                    TextField("127.0.0.1", text: $model.host).textFieldStyle(.roundedBorder).multilineTextAlignment(.trailing).frame(width: 150)
                }
            }
            Toggle("Let other Macs ask to join", isOn: $model.acceptVolunteers)
            if model.acceptVolunteers {
                note("Opens the port on this Mac's tailscale address, for joining only. Who has the command can join, so give it to your own Macs only.")
                Toggle("On the local network too", isOn: $model.volunteersOnLAN)
                if case .serving = model.phase, !model.needsRestart {
                    if let join = model.joinCommand { copy("Copy the command for the other Mac", join) }
                    else { note("This Mac has no Tailscale address, so nobody can reach it. Turn Tailscale on, then Sleep and Wake up. Or allow the local network too.") }
                }
            }
            if case .serving(let url) = model.phase { copy("Copy the address for programs here", url + "/api/embed") }
            if let vision = model.visionStatus { note(vision.prefix(1).uppercased() + vision.dropFirst()) }
            if let e = model.v2Error { note(e) }
            if model.needsRestart { Button { model.restart() } label: { Label("Restart to use this", systemImage: "arrow.clockwise") }.buttonStyle(Press(kind: .primary)) }
        }
        .toggleStyle(Wide())
        .font(Type.body).foregroundStyle(Theme.soft)
    }

    private func note(_ s: String) -> some View { Text(s).font(Type.small).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true) }
    private func copy(_ words: String, _ what: String) -> some View {
        Button { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(what, forType: .string); model.copied = words } label: {
            Label(model.copied == words ? "Copied" : words, systemImage: model.copied == words ? "checkmark" : "doc.on.doc")
        }
        .buttonStyle(Press(height: 36))
    }
}

/// Words on the left, the switch on the right edge.
struct Wide: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack {
            configuration.label
            Spacer()
            Toggle("", isOn: configuration.$isOn).labelsHidden().toggleStyle(.switch).controlSize(.small)
        }
    }
}
