import ANEEmbedCore
import ANEEmbedHTTP
import AppKit
import SwiftUI

/// Pictures of the panel in every state from made-up data, for the README and to look at a change:
/// ANEEmbedBar --snapshot <folder>
@MainActor
enum Snapshot {
    static func run(_ folder: String) {
        do { try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true) } catch { fail(error) }
        for (name, model) in models { save(StatusView(model: model, still: true), "\(folder)/panel-\(name).png", controls: model.asking || model.showSettings) }
    }

    static func mac(_ name: String, _ kind: Mac.Kind, _ state: Mac.State, texts: Int = 0, rate: Double = 0, errors: Int = 0) -> Mac {
        Mac(id: name, name: name, kind: kind, state: state, texts: texts, errors: errors, rate: rate, ssh: kind == .helper ? "me@\(name).example" : nil)
    }

    static func model(_ macs: [Mac], phase: AppModel.Phase = .serving("http://127.0.0.1:11435"), _ change: (AppModel) -> Void = { _ in }) -> AppModel {
        let m = AppModel(sample: true)
        (m.macs, m.phase, m.rate) = (macs, phase, macs.reduce(0) { $0 + $1.rate })
        m.texts = 128_450
        m.history = (0..<60).map { i in
            let t = Double(i)
            if m.rate == 0 { return i < 21 ? max(0, 180 - t * t * 0.45) : 0 }
            return i < 9 ? 0 : m.rate * (0.86 + 0.13 * sin(t / 3) + 0.05 * cos(t * 1.7))
        }
        m.peak = 312
        (m.cpuPercent, m.memoryMB) = (6, 612)
        (m.system.cpuPercent, m.system.ramUsedGB, m.system.ramTotalGB, m.system.gpuPercent) = (18, 41, 64, 7)
        (m.system.aneUtilization, m.system.aneBandwidthGBs) = m.rate > 0 ? (92, 41) : (0, 0)
        let at = Calendar.current.date(from: DateComponents(year: 2026, month: 12, day: 26, hour: 14, minute: 12, second: 33))!
        let last: [(Double, Int, Double)] = [(0, 256, 1384), (2, 256, 1410), (5, 12, 74)]
        m.stats.lastRequests = last.enumerated().map { i, r in .init(id: i, at: at.addingTimeInterval(-r.0), texts: r.1, tokens: r.1 * 60, milliseconds: r.2) }
        change(m)
        return m
    }

    static var models: [(String, AppModel)] {
        let reef = mac("reef", .this, .working, texts: 86_112, rate: 187), idle = mac("reef", .this, .ready, texts: 86_112)
        let tide = mac("tide", .helper, .working, texts: 27_904, rate: 61), lagoon = mac("lagoon", .helper, .working, texts: 14_434, rate: 38)
        let ready = [idle, mac("tide", .helper, .ready, texts: 27_904), mac("lagoon", .helper, .ready, texts: 14_434)]
        return [
            ("working", model([reef, tide, lagoon])),
            ("ready", model(ready)),
            ("alone", model([idle])),
            ("joining", model([reef, tide, mac("lagoon", .helper, .joining("sending the model", 0.43))])),
            ("trouble", model([idle, mac("tide", .helper, .away("it does not answer"), texts: 27_904), mac("lagoon", .helper, .failed("it knows no key of this Mac. Once in Terminal: ssh-copy-id me@lagoon.example"))])),
            ("paused", model([mac("reef", .this, .paused, texts: 86_112), mac("tide", .helper, .paused, texts: 27_904), mac("lagoon", .guest, .away("it has not asked for work for 3 min"), texts: 14_434)])),
            ("open", model(ready) { $0.opened = "tide" }),
            ("add", model([idle, mac("tide", .helper, .ready, texts: 27_904)]) { ($0.asking, $0.nearby) = (true, [("harbor", "harbor"), ("lagoon", "me@lagoon.example"), ("shell", "shell")]) }),
            ("asleep", model([mac("reef", .this, .paused), mac("tide", .helper, .paused)], phase: .stopped)),
            ("waking", model([mac("reef", .this, .joining("waking up", nil))], phase: .loading)),
            ("failed", model([mac("reef", .this, .failed(""))], phase: .failed("Port 11435 is used by another program. Quit that one, or choose another port in Settings"))),
            ("settings", model([idle]) { ($0.showSettings, $0.joinCommand) = (true, "curl …") }),
        ]
    }

    /// The glow of a working Chippy needs the first way, text fields and switches the second.
    private static func save(_ view: some View, _ to: String, controls: Bool) {
        if !controls {
            let r = ImageRenderer(content: view)
            r.scale = 2
            guard let i = r.cgImage, let png = NSBitmapImageRep(cgImage: i).representation(using: .png, properties: [:]) else { fail(CocoaError(.fileWriteUnknown)) }
            do { try png.write(to: URL(fileURLWithPath: to)) } catch { fail(error) }
            return print("\(to)  \(i.width / 2)x\(i.height / 2)")
        }
        let h = NSHostingView(rootView: view)
        let w = NSWindow(contentRect: .zero, styleMask: .borderless, backing: .buffered, defer: false)
        w.contentView = h
        for _ in 0..<2 {
            h.setFrameSize(h.fittingSize)
            w.setContentSize(h.fittingSize)
            h.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        }
        let b = h.bounds, scale: CGFloat = 2
        let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(b.width * scale), pixelsHigh: Int(b.height * scale), bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                   colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        rep.size = b.size
        h.cacheDisplay(in: b, to: rep)
        do { try rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: to)) } catch { fail(error) }
        print("\(to)  \(Int(b.width))x\(Int(b.height))")
    }

    private static func fail(_ e: Error) -> Never {
        FileHandle.standardError.write(Data("Chippy: \(e.localizedDescription)\n".utf8))
        exit(1)
    }
}
