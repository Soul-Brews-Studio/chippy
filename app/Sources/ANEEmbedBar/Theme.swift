import AppKit
import SwiftUI

enum Theme {
    static let mint = Color(red: 0.42, green: 0.93, blue: 0.75)
    static let sky = Color(red: 0.45, green: 0.72, blue: 1.0)
    static let peach = Color(red: 1.0, green: 0.66, blue: 0.55)
    static let lemon = Color(red: 1.0, green: 0.86, blue: 0.45)
    static let bad = Color(red: 1.0, green: 0.48, blue: 0.45)
    static let chipTop = Color(red: 0.62, green: 0.98, blue: 0.84)
    static let chipBottom = Color(red: 0.36, green: 0.80, blue: 0.86)
    static let pin = Color(red: 0.55, green: 0.62, blue: 0.72)
    static let ink = Color(red: 0.10, green: 0.14, blue: 0.20)
    static let card = Color.white.opacity(0.06), raised = Color.white.opacity(0.09), hover = Color.white.opacity(0.17), line = Color.white.opacity(0.12)
    static let text = Color.white.opacity(0.95), soft = Color.white.opacity(0.82), muted = Color.white.opacity(0.62)
}

enum Size {
    static let panel: CGFloat = 392, pad: CGFloat = 16, gap: CGFloat = 12, radius: CGFloat = 14, button: CGFloat = 44
}

/// Nothing in the panel is smaller than 12 points.
enum Type {
    static let small = Font.system(size: 12), body = Font.system(size: 14), strong = Font.system(size: 14, weight: .semibold)
    static let name = Font.system(size: 16, weight: .semibold), title = Font.system(size: 18, weight: .bold, design: .rounded)
    static let number = Font.system(size: 44, weight: .heavy, design: .rounded)
}

/// A card: one level only, never a card in a card.
struct Card<Content: View>: View {
    var title: String?
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let title { Text(title).font(Type.strong).foregroundStyle(Theme.soft) }
            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .modifier(Plate())
    }
}

struct Plate: ViewModifier {
    func body(content: Content) -> some View {
        content.background(Theme.card).clipShape(RoundedRectangle(cornerRadius: Size.radius))
            .overlay(RoundedRectangle(cornerRadius: Size.radius).strokeBorder(Theme.line))
    }
}

/// Buttons of one height. The whole face can be clicked, and the pointer says so.
struct Press: ButtonStyle {
    enum Kind { case primary, plain, quiet }
    var kind: Kind = .plain
    var height = Size.button
    var wide = true
    @State private var over = false
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Type.strong)
            .foregroundStyle(!enabled ? Theme.muted : kind == .primary ? Theme.ink : over ? Theme.text : Theme.soft)
            .padding(.horizontal, kind == .quiet ? 8 : 14)
            .frame(maxWidth: wide ? .infinity : nil, minHeight: height)
            .background(face(configuration.isPressed), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(kind == .plain ? Theme.line : .clear))
            .contentShape(RoundedRectangle(cornerRadius: 10))
            .hand($over)
    }
    private func face(_ pressed: Bool) -> Color {
        switch kind {
        case .primary: return !enabled ? Theme.raised : Theme.mint.opacity(pressed ? 0.75 : over ? 1 : 0.9)
        case .plain: return pressed || over ? Theme.hover : Theme.raised
        case .quiet: return pressed || over ? Theme.raised : .clear
        }
    }
}

/// The one action of a row.
struct Round: ButtonStyle {
    @State private var over = false
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: .bold)).foregroundStyle(over ? Theme.text : Theme.soft)
            .frame(width: 34, height: 34)
            .background(configuration.isPressed || over ? Theme.hover : Theme.raised, in: Circle())
            .overlay(Circle().strokeBorder(Theme.line))
            .contentShape(Circle())
            .hand($over)
    }
}

extension View {
    /// The hand over what can be clicked.
    func hand(_ over: Binding<Bool>) -> some View {
        onHover { inside in
            over.wrappedValue = inside
            if inside { NSCursor.pointingHand.push() } else { NSCursor.pop() }
        }
    }
}

struct Bar: View {
    var share: Double
    var body: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.raised)
                Capsule().fill(Theme.sky).frame(width: max(6, g.size.width * share))
            }
        }
        .frame(height: 6)
        .animation(.easeOut(duration: 0.6), value: share)
    }
}

/// A small ring: fraction filled in tint.
struct Ring: View {
    let fraction: Double
    let tint: Color
    var body: some View {
        ZStack {
            Circle().stroke(Theme.card, lineWidth: 4)
            Circle().trim(from: 0, to: max(0, min(1, fraction)))
                .stroke(tint, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                .rotationEffect(.degrees(-90))
        }
        .frame(width: 22, height: 22)
    }
}
