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
            model.switches = SwitchCatalog.load(from: checkout ?? testedRepository)
            model.gameFolderChecked = ("/Games/Title", true)
            model.builds.builds = [BuildInfo(path: URL(fileURLWithPath: "/tmp/BareMetalVI"), branch: "beta", commit: "abc123456", subject: "",
                                             commitDate: nil, arm64Built: Date(), sourceSupportsArm64: true, hasHardwareRays: true, managed: false)]
            run(model.runner)
            return model
        }
        func draw(_ name: String, _ size: CGSize?, dark: Bool, _ model: AppModel, _ view: some View) throws {
            if let only, !only.contains(name) { return }
            let theme = Theme.dusk
            let host = NSHostingView(rootView: view.environment(model).environment(\.theme, theme).environment(\.controlActiveState, .key)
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
        for (mode, dark) in [("light", false), ("dark", true)] {
            // The first start, one picture for each screen.
            func setup(_ name: String, _ change: (AppModel) -> Void = { _ in }) throws {
                let model = AppModel(settings: SettingsStore(persisting: false))
                model.mac = ChoicesTests.m5Pro
                model.settings.data.setupFinished = false
                model.settings.data.gameFolder = "/Games/Title"
                model.gameFolderChecked = ("/Games/Title", true)
                model.setup.checkSeen = true
                change(model)
                let fake = FakeSetup(open: [])
                fake.fixed = model.setup.report
                model.setup.service = fake
                try draw("setup-\(name)-\(mode)", small, dark: dark, model, SetupView())
            }
            try setup("1-welcome") { $0.settings.data.setupFinished = nil }
            try setup("2-game") { $0.settings.data.gameFolder = nil }
            try setup("2-game-found") { $0.settings.data.gameFolder = nil; $0.foundGames = [Shell.home.appendingPathComponent("Downloads/My Game")] }
            try setup("3-mac") { $0.setup.report = FakeSetup.report(open: ["version", "prepare"]); $0.setup.checkSeen = false }
            try setup("3-mac-space") { $0.setup.report = FakeSetup.report(open: ["disk", "version", "prepare"]) }
            try setup("3-mac-stop") { $0.setup.report = FakeSetup.report(stop: "chip") }
            try setup("4-tools") { $0.setup.report = FakeSetup.report(open: ["converter", "version", "prepare"]) }
            try setup("4-tools-work") {
                $0.setup.report = FakeSetup.report(open: ["version", "prepare"])
                $0.setup.running = .installVersion
                $0.setup.line = SetupLine(step: "Downloading", percent: 12, left_s: 240, state: .working, detail: "The program that runs your game is downloaded. This takes a few minutes.")
            }
            try setup("5-prepare") { $0.setup.report = FakeSetup.report(open: ["prepare"]) }
            try setup("5-prepare-work") {
                $0.setup.report = FakeSetup.report(open: ["prepare"])
                $0.setup.running = .prepare
                $0.setup.line = SetupLine(step: "Preparing the game", percent: 41, left_s: 1260, state: .working, detail: "You can go on using the Mac.")
            }
            try setup("5-prepare-failed") {
                $0.setup.report = FakeSetup.report(open: ["prepare"])
                $0.setup.failure = "The disk is full. Make space, then go on."
            }
            try setup("5-prepare-space") {
                $0.setup.report = FakeSetup.report(open: ["prepare"])
                $0.setup.failure = "The disk is full. Make space, then go on."
                $0.setup.help = .freeSpace
            }
            try setup("6-ready") { $0.setup.report = FakeSetup.report() }
            try setup("6-ready-older") {
                $0.setup.report = SetupReport(version: 1, items: [SetupItem(id: "prepare", state: .ok, title: "Preparing the game",
                    detail: "The first start prepares the game. It takes about an hour, once.", value: "at_start")])
            }

            try draw("home-\(mode)", normal, dark: dark, model(ChoicesTests.m5Pro), MainView())
            try draw("home-small-\(mode)", CGSize(width: 820, height: 600), dark: dark, model(ChoicesTests.m3), MainView())
            let update = model(ChoicesTests.m1)
            update.updateReady = true
            try draw("home-update-\(mode)", normal, dark: dark, update, MainView())
            let again = model(ChoicesTests.m5Pro) { $0.state = .finished(1) }
            try draw("home-again-\(mode)", normal, dark: dark, again, MainView())
            let preparing = model(ChoicesTests.m5Pro)
            preparing.setup.running = .prepare
            preparing.setup.line = SetupLine(step: "Preparing the game", percent: 41, left_s: 1260, state: .working)
            try draw("home-preparing-\(mode)", normal, dark: dark, preparing, MainView())
            let playing = model(ChoicesTests.m5Pro) { runner in
                runner.state = .running
                runner.started = Date().addingTimeInterval(-1300)
                runner.progress.stage = .world
            }
            playing.controllers.name = "DualSense Wireless Controller"
            try draw("home-playing-\(mode)", normal, dark: dark, playing, MainView())

            let areas = model(ChoicesTests.m5Pro)
            areas.settings.data.picks[.sound] = "muted"
            areas.backups = [SaveBackup(folder: URL(fileURLWithPath: "/b/1"), date: Date(timeIntervalSince1970: 1_798_000_000), beforeRestore: false),
                             SaveBackup(folder: URL(fileURLWithPath: "/b/2"), date: Date(timeIntervalSince1970: 1_797_000_000), beforeRestore: true)]
            areas.builds.builds[0].path = ProcessInfo.processInfo.environment["BMVI_RENDER_CHECKOUT"].map { URL(fileURLWithPath: $0) } ?? testedRepository
            areas.loadKeys()
            XCTAssertNotNil(areas.keyMap)
            for area in [Area.controls, .saves, .help] {
                areas.area = area
                try draw("\(area)-\(mode)", normal, dark: dark, areas, MainView())
            }
            try draw("controls-whole-\(mode)", CGSize(width: 900, height: 1500), dark: dark, areas, ControlsView())
            try draw("help-file-\(mode)", nil, dark: dark, areas,
                     HelpFileView(file: HelpFile(text: "== This Mac\nApple M5 Pro, 48 GB\npicture: Balanced\n\n== Log of the game\n<home>/Library/Logs/x"), done: {}))
            areas.settings.data.switchValues = ["BAREMETAL_FAST_HASH": "0"]
            if let newer = ProcessInfo.processInfo.environment["BMVI_RENDER_KEYS"] {
                let other = model(ChoicesTests.m5Pro)
                other.builds.builds[0].path = URL(fileURLWithPath: newer)
                other.loadKeys()
                try draw("controls-newer-keys-\(mode)", CGSize(width: 900, height: 1500), dark: dark, other, ControlsView())
            }
            for page in SettingsPage.allCases {
                try draw("settings-\(page)-\(mode)", CGSize(width: 960, height: 620), dark: dark, areas, SettingsPane(page: page))
            }
            try draw("settings-picture-whole-\(mode)", CGSize(width: 960, height: 1900), dark: dark, areas, SettingsPane(page: .picture))
            try draw("settings-picture-m1-\(mode)", CGSize(width: 960, height: 1900), dark: dark, model(ChoicesTests.m1), SettingsPane(page: .picture))
        }
        try draw("long-start-light", nil, dark: false, big, LongStartView(start: .init(translate: true, shaders: true), go: {}, cancel: {}))
        try draw("long-start-dark", nil, dark: true, big, LongStartView(start: .init(translate: true, shaders: true), go: {}, cancel: {}))
        try draw("long-start-size-light", nil, dark: false, big, LongStartView(start: .init(translate: true, shaders: false, small: true), go: {}, cancel: {}))
        try draw("info-frames-dark", nil, dark: true, big, ChoiceInfo(choice: Choices.table.first { $0.id == .frames }!))
        try draw("info-sharpness-light", nil, dark: false, big, ChoiceInfo(choice: Choices.table.first { $0.id == .sharpness }!))

        let starting = model(ChoicesTests.m5Pro) { runner in
            runner.state = .starting
            runner.started = Date().addingTimeInterval(-700)
            runner.progress.detail = "96 of 333 parts done. About 40 minutes in all. You can use the Mac meanwhile."
            runner.output = ["Lifting the title for the arm64 host into /Users/player/Library/Application Support/BareMetalVI Launcher/lift/0123456789ab-01234567",
                             "This takes about 40 minutes, once per game build. Later runs reuse the lift.", "21:04:11 compile 333 of 333 units with 12 jobs"]
        }
        try draw("run-first-light", normal, dark: false, starting, RunPanel())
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
        try draw("run-world-dark", small, dark: true, playing, RunPanel())
        try draw("run-world-light", small, dark: false, playing, RunPanel())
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
        try draw("run-over-dark", small, dark: true, over, RunPanel())
        try draw("run-over-details-light", CGSize(width: 1100, height: 900), dark: false, over, ResultsPanel(details: true).padding(20))
        let fault = model(ChoicesTests.m5Pro) { runner in
            runner.state = .finished(1)
            runner.logURL = over.runner.logURL
            runner.record = over.runner.record
            runner.summary = over.runner.summary
        }
        try draw("run-fault-light", small, dark: false, fault, RunPanel())
        try draw("run-over-light", small, dark: false, over, RunPanel())
        for (mode, dark) in [("light", false), ("dark", true)] {
            let stopped = model(ChoicesTests.m5Pro) { runner in
                runner.state = .finished(1)
                runner.failure = StartFailure(lines: ["  build          unknown", "01:16:25 lift FAILED title (see /lift/title/lift.log)", "The end of /lift/title/lift.log:", "Error: 3 stubbed functions not in the known list"],
                                              file: URL(fileURLWithPath: "/nowhere"), game: "/Games/Title")
            }
            try draw("home-not-started-\(mode)", normal, dark: dark, stopped, MainView())
            try draw("run-not-started-\(mode)", small, dark: dark, stopped, RunPanel())
            try draw("why-it-stopped-\(mode)", nil, dark: dark, stopped, StartFailureSheet(failure: stopped.runner.failure!) {})
        }
        try draw("long-start-other-copy", nil, dark: false, big, LongStartView(start: .init(translate: true, shaders: true), title: TitleFile(fingerprint: "ba7816bf8f01", size: 123_456_789), go: {}, cancel: {}))
    }
}
