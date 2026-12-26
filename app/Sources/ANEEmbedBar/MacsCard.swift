import ANEEmbedHTTP
import SwiftUI

/// The Macs that make vectors together: a name, a state in a word, one button. A click on a row tells more about it.
struct MacsCard: View {
    @ObservedObject var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(model.macs.enumerated()), id: \.element.id) { i, mac in
                MacRow(model: model, mac: mac, open: model.opened == mac.id)
                    .background(i % 2 == 1 ? Color.white.opacity(0.035) : .clear)
            }
            if case .serving = model.phase {
                Rectangle().fill(Theme.line).frame(height: 1)
                if model.asking { AddMac(model: model) } else {
                    Button { model.ask() } label: { Label("Add a Mac", systemImage: "plus") }
                        .buttonStyle(Press(kind: .quiet)).help("Let another Mac's Neural Engine help")
                }
            }
        }
        .modifier(Plate())
    }
}

struct MacRow: View {
    @ObservedObject var model: AppModel
    var mac: Mac
    var open: Bool
    @State private var over = false

    private var color: Color {
        switch mac.state {
        case .working: return Theme.mint
        case .ready: return Theme.sky
        case .paused: return Theme.muted
        case .joining: return Theme.lemon
        case .away: return Theme.peach
        case .failed: return Theme.bad
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 11) {
                Button { model.opened = open ? nil : mac.id } label: { line }.buttonStyle(.plain).accessibilityHint(open ? "Tells less" : "Tells more")
                if let (icon, words) = action {
                    Button { model.press(mac) } label: { Image(systemName: icon) }
                        .buttonStyle(Round()).help(words).accessibilityLabel(words)
                }
            }
            .frame(minHeight: 40)
            if case .joining(_, let share?) = mac.state { Bar(share: share) }
            if let why = mac.why, !open, mac.kind != .this { note(why.prefix(1).uppercased() + why.dropFirst() + ".").lineLimit(2) }
            if let c = mac.command {
                Button { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(c, forType: .string); model.copied = c } label: {
                    Label(model.copied == c ? "Copied" : "Copy the command", systemImage: model.copied == c ? "checkmark" : "doc.on.doc")
                }
                .buttonStyle(Press(height: 34, wide: false)).padding(.leading, 21)
            }
            if open { more }
        }
        .padding(.leading, 14).padding(.trailing, 10).padding(.vertical, 8)
        .background(over ? Color.white.opacity(0.04) : .clear)
        .contentShape(Rectangle())
        .hand($over)
        .contextMenu { if mac.kind != .this { Button("Take \(mac.name) out") { model.takeOut(mac) } } }
    }

    /// Who, how, and how much.
    private var line: some View {
        HStack(spacing: 11) {
            Circle().fill(color).frame(width: 10, height: 10)
            VStack(alignment: .leading, spacing: 2) {
                Text(mac.name).font(Type.name).foregroundStyle(Theme.text).lineLimit(1).truncationMode(.middle)
                HStack(spacing: 5) {
                    Text(mac.word).foregroundStyle(color)
                    if mac.kind == .this { Text("· this Mac").foregroundStyle(Theme.muted) }
                }
                .font(Type.small).lineLimit(1)
            }
            Spacer(minLength: 4)
            VStack(alignment: .trailing, spacing: 2) {
                if mac.state == .working || mac.rate >= 1 { Text("\(Int(mac.rate.rounded()))/s").font(Type.strong).foregroundStyle(Theme.text) }
                if mac.texts > 0 { Text("\(mac.texts.formatted()) texts").font(Type.small).foregroundStyle(Theme.muted) }
            }
            .monospacedDigit().fixedSize()
        }
        .contentShape(Rectangle())
    }

    /// What the button does now.
    private var action: (String, String)? {
        switch mac.state {
        case .working, .ready: return ("pause.fill", "Pause \(mac.name)")
        case .paused: return ("play.fill", mac.kind == .this ? "Let this Mac work again" : "Let \(mac.name) help again")
        case .joining: return mac.kind == .this ? nil : ("xmark", "Stop this")
        case .away where mac.kind == .guest: return nil         // it has to come by itself
        case .away, .failed: return ("arrow.clockwise", "Try again now")
        }
    }

    private var more: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let why = mac.why, mac.kind != .this { note(why.prefix(1).uppercased() + why.dropFirst() + ".") }
            switch mac.kind {
            case .this: note("Chippy runs here. Paused, it still helps out when nobody else is there.")
            case .helper: note("It comes in over ssh as \(mac.ssh ?? mac.name). Its program ends when you pause it or when Chippy sleeps.")
            case .guest: note("It joined by itself, with the join command, and is there as long as that runs.")
            case .peer: note("This pool calls it at \(mac.id).")
            }
            if mac.errors > 0 { note("\(mac.errors) \(mac.errors == 1 ? "part" : "parts") went wrong and \(mac.errors == 1 ? "was" : "were") done again.") }
            if mac.kind != .this { Button("Take \(mac.name) out") { model.takeOut(mac) }.buttonStyle(Press(height: 34, wide: false)).padding(.leading, 21) }
        }
        .padding(.bottom, 4)
    }

    private func note(_ s: String) -> some View {
        Text(s).font(Type.small).foregroundStyle(Theme.soft).fixedSize(horizontal: false, vertical: true).padding(.leading, 21)
    }
}

/// Asks which Mac shall help. The Macs of the tailnet are one click away.
struct AddMac: View {
    @ObservedObject var model: AppModel
    @FocusState private var focused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Which Mac shall help?").font(Type.strong).foregroundStyle(Theme.text)
            if !model.nearby.isEmpty {
                Row(spacing: 8) {
                    ForEach(model.nearby, id: \.ssh) { m in
                        Button(m.name) { model.typed = m.ssh; focused = true }.buttonStyle(Press(height: 34, wide: false)).help(m.ssh)
                    }
                }
            }
            HStack(spacing: 8) {
                TextField("", text: $model.typed, prompt: Text("name in ssh, like mini or me@mini").foregroundStyle(Theme.muted))
                    .textFieldStyle(.plain).font(Type.body).foregroundStyle(Theme.text).focused($focused).onSubmit { model.add() }
                    .accessibilityLabel("The other Mac's name in ssh")
                    .padding(.horizontal, 12).frame(height: Size.button)
                    .background(Theme.raised, in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(focused ? Theme.mint.opacity(0.8) : Theme.line))
                Button("Add") { model.add() }.buttonStyle(Press(kind: .primary, wide: false)).disabled(model.typed.isEmpty)
            }
            if let m = model.message { Text(m).font(Type.small).foregroundStyle(Theme.peach).fixedSize(horizontal: false, vertical: true) }
            Text("This Mac signs in there with ssh and starts a small program. That Mac sees the texts it turns into vectors. The first time it gets the model (1.3 GB) and needs some minutes.")
                .font(Type.small).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            Button("Not now") { model.asking = false }.buttonStyle(Press(kind: .quiet, height: 30, wide: false)).padding(.leading, -8)
        }
        .padding(14)
        .onAppear { focused = true }
    }
}

/// Puts its children side by side, and goes on in the next line when the width is used up.
struct Row: Layout {
    var spacing: CGFloat
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let r = places(proposal.width ?? .infinity, subviews)
        return CGSize(width: proposal.width ?? r.width, height: r.height)
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (v, p) in zip(subviews, places(bounds.width, subviews).at) { v.place(at: CGPoint(x: bounds.minX + p.x, y: bounds.minY + p.y), proposal: .unspecified) }
    }
    private func places(_ width: CGFloat, _ views: Subviews) -> (at: [CGPoint], width: CGFloat, height: CGFloat) {
        var at: [CGPoint] = [], x: CGFloat = 0, y: CGFloat = 0, line: CGFloat = 0, widest: CGFloat = 0
        for v in views {
            let s = v.sizeThatFits(.unspecified)
            if x > 0, x + s.width > width { (x, y, line) = (0, y + line + spacing, 0) }
            at.append(CGPoint(x: x, y: y))
            (x, line) = (x + s.width + spacing, max(line, s.height))
            widest = max(widest, x - spacing)
        }
        return (at, widest, y + line)
    }
}
