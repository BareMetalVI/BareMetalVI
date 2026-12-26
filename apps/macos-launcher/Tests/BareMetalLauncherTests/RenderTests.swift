import SwiftUI
import XCTest
@testable import BareMetalLauncher

/// Draws the main views into PNG files without a window on the screen, for a look at them:
/// BMVI_RENDER=<folder> swift test --filter RenderTests. The art is a plain gradient.
final class RenderTests: XCTestCase {
    @MainActor
    func testRender() throws {
        guard let path = ProcessInfo.processInfo.environment["BMVI_RENDER"] else { throw XCTSkip("BMVI_RENDER is not set") }
        let only = ProcessInfo.processInfo.environment["BMVI_RENDER_ONLY"].map { Set($0.split(separator: " ").map(String.init)) }
        let folder = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let small = CGSize(width: 1100, height: 700), normal = CGSize(width: 1280, height: 800), whole = CGSize(width: 1100, height: 1300)

        func model(_ mac: Mac, run: (GameRunner) -> Void = { _ in }) -> AppModel {
            let model = AppModel(settings: SettingsStore(persisting: false))
            model.mac = mac
            model.settings.data.gameFolder = "/Games/Title"
            // The switch list decides what is locked: another checkout's, such as beta's, with BMVI_RENDER_CHECKOUT.
            let checkout = ProcessInfo.processInfo.environment["BMVI_RENDER_CHECKOUT"].map { URL(fileURLWithPath: $0) }
            model.switches = SwitchCatalog.load(from: checkout ?? Shell.builtFromRepository)
            model.gameFolderChecked = ("/Games/Title", true)
            model.builds.builds = [BuildInfo(path: URL(fileURLWithPath: "/tmp/BareMetalVI"), branch: "beta", commit: "abc123456", subject: "",
                                             commitDate: nil, arm64Built: Date(), sourceSupportsArm64: true, hasHardwareRays: true, managed: false)]
            run(model.runner)
            return model
        }
        func draw(_ name: String, _ size: CGSize?, dark: Bool, _ model: AppModel, _ view: some View) throws {
            if let only, !only.contains(name) { return }
            let theme = Theme.dusk
            let host = NSHostingView(rootView: view.environment(model).environment(\.theme, theme).tint(theme.accent)
                .background(Color(nsColor: .windowBackgroundColor)))
            let window = NSWindow(contentRect: .init(origin: .zero, size: size ?? host.fittingSize), styleMask: size == nil || name.hasPrefix("settings") ? [.borderless] : [.titled, .fullSizeContentView], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.titlebarAppearsTransparent = true
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            window.contentView = host
            host.frame = .init(origin: .zero, size: size ?? host.fittingSize)
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.4))
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: folder.appendingPathComponent(name + ".png"))
        }

        let big = model(ChoicesTests.m5Pro)
        try draw("main-dark", normal, dark: true, big, HomeView())
        try draw("main-light", normal, dark: false, big, HomeView())
        try draw("main-small-light", small, dark: false, big, HomeView())
        try draw("main-whole-dark", whole, dark: true, big, HomeView())
        let little = model(ChoicesTests.m1)
        little.choose(.quality)
        little.settings.data.switchValues = ["BAREMETAL_FAST_HASH": "0"]
        try draw("main-m1-light", whole, dark: false, little, HomeView())
        try draw("main-m3-small-dark", small, dark: true, model(ChoicesTests.m3), HomeView())
        let empty = AppModel(settings: SettingsStore(persisting: false))
        empty.mac = ChoicesTests.m4Pro
        try draw("first-small-light", small, dark: false, empty, HomeView())

        try draw("long-start-light", nil, dark: false, big, LongStartView(start: .init(translate: true, shaders: true), go: {}, cancel: {}))
        try draw("long-start-dark", nil, dark: true, big, LongStartView(start: .init(translate: true, shaders: true), go: {}, cancel: {}))
        try draw("info-frames-dark", nil, dark: true, big, ChoiceInfo(choice: Choices.table.first { $0.id == .frames }!))
        try draw("info-sharpness-light", nil, dark: false, big, ChoiceInfo(choice: Choices.table.first { $0.id == .sharpness }!))

        let starting = model(ChoicesTests.m5Pro) { runner in
            runner.state = .starting
            runner.started = Date().addingTimeInterval(-700)
            runner.progress.detail = "96 of 333 parts done. About 40 minutes in all, once for each size. You can use the Mac meanwhile."
            runner.output = ["Lifting the title for the arm64 host into /Users/player/Library/Application Support/BareMetalVI Launcher/lift/0123456789ab-01234567",
                             "This takes about 40 minutes, once per game build. Later runs reuse the lift.", "21:04:11 compile with 12 jobs"]
        }
        try draw("run-first-light", normal, dark: false, starting, HomeView(side: .run))
        let playing = model(ChoicesTests.m5Pro) { runner in
            runner.state = .running
            runner.started = Date().addingTimeInterval(-1300)
            runner.lastPictures = Date().addingTimeInterval(-34)
            runner.progress.stage = .world
            runner.progress.detail = "In the first minutes the game may freeze for a while: more shaders are made."
            runner.progress.generates = true
            runner.progress.realFPS = 23.3
            runner.progress.shownFPS = 46.4
            runner.progress.samples = (0..<80).map { FPSSample(seconds: Double($0) * 3, fps: 23 + 3 * sin(Double($0) / 5)) }
            runner.logTail = (0..<30).map { "2026-12-26T10:05:\(10 + $0).000000Z  INFO baremetal_gpu::native::glue: native draws so far frame=\($0 * 64)" }
        }
        try draw("run-world-dark", small, dark: true, playing, HomeView(side: .run))
        try draw("run-world-light", small, dark: false, playing, HomeView(side: .run))
        let over = model(ChoicesTests.m5Pro) { runner in
            runner.state = .finished(0)
            runner.started = Date().addingTimeInterval(-1300)
            runner.logURL = URL(fileURLWithPath: "/tmp/runs/x/baremetal.log")
            runner.record = RunRecord(buildName: "BareMetalVI (beta)", buildPath: "/tmp/BareMetalVI", commit: "abc123456", preset: "Quality",
                                      started: Date().addingTimeInterval(-1300), ended: Date(), shotsPath: "/tmp/shots", switches: [:])
            runner.summary = """
                -- in short (times in minutes count from the start)
                  Mac:             macOS 27.2, Apple M5 Pro, 48 GB
                  commit:          abc123456
                  console:         series-x
                  option:          --hardware-rays
                  set by hand:     none
                  in the world:    17.2 min, from 1.4 min on, 23512 real pictures
                  picture time:    median 42.1 ms, the slowest tenth 58.3 ms or more
                  highest memory:  program 21345 MB, Metal 12034 MB, needed by the title 14021 MB
                  stood still over 1 s: 4, together 9.1 s, the longest 3.2 s at 2.1 min
                  GPU errors:      none
                  ended:           normally
                """
        }
        try draw("run-over-dark", small, dark: true, over, HomeView(side: .run))
        try draw("run-over-light", small, dark: false, over, HomeView(side: .run))
        big.settingsPage = .general
        try draw("settings-general-light", CGSize(width: 960, height: 620), dark: false, big, SettingsSheet())
        big.settingsPage = .switches
        try draw("settings-switches-dark", CGSize(width: 960, height: 620), dark: true, big, SettingsSheet())
        big.settingsPage = .builds
        try draw("settings-builds-light", CGSize(width: 960, height: 620), dark: false, big, SettingsSheet())
    }
}
