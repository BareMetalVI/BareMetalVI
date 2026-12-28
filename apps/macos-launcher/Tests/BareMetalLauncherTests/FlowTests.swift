import XCTest
@testable import BareMetalLauncher

/// Stands in for the bundled setup program; it prints the same JSON. Tests and pictures only.
final class FakeSetup: SetupService, @unchecked Sendable {
    static let actions = [("macos", "open_settings"), ("chip", "none"), ("disk", "free_space"), ("game", "choose_game"), ("tools", "install_tools"),
                          ("converter", "get_converter"), ("version", "install_version"), ("prepare", "prepare")]
    static let titles = ["macos": "macOS", "chip": "Chip", "disk": "Free space", "game": "Your game", "tools": "Apple's tools",
                         "converter": "Apple's graphics converter", "version": "The game's Mac program", "prepare": "Preparing the game"]

    /// The program's own words (apps/baremetal-setup/src/check.rs): fine, and missing.
    static let details = [
        "macos": ("macOS 26.1 is new enough.", "This Mac has macOS 14.7. The game needs macOS 15 or newer: install the update in System Settings, then open the launcher again."),
        "chip": ("Apple M5 Pro can run the game.", "This Mac has an Intel processor. The game needs a Mac with an Apple chip (M1 or newer)."),
        "disk": ("61 GB are free. That is enough.", "12 GB are free, and the next steps need 20 GB. Delete or move at least 8 GB that you do not need."),
        "game": ("Your copy of the game was found.", "The game folder is not where it was. Choose it again."),
        "tools": ("Apple's free tools are installed.", "Apple's free command line tools are missing. The launcher asks macOS to install them: click Install in the window that opens. No Apple Account is needed."),
        "converter": ("Apple's graphics converter is installed.", "Apple's free graphics converter is missing. The launcher opens Apple's page: download “Metal shader converter” for macOS there (Apple asks you to sign in), then open the file from your Downloads and follow it. The launcher goes on by itself."),
        "version": ("The program that runs your game is installed.", "The program that runs your game is not installed yet. The launcher downloads and builds it, in about 10 minutes."),
        "prepare": ("The game is prepared.", "The game is prepared for your Mac once. This takes about an hour. You can go on using the Mac, and you can stop: the next time it goes on where it was."),
    ]

    static func json(open: Set<String> = [], stop: String? = nil) -> String {
        let items = actions.map { id, action in
            let bad = open.contains(id) || id == stop
            let state = id == stop ? "stop" : (bad ? "fix" : "ok")
            return #"{"id":"\#(id)","state":"\#(state)","title":"\#(titles[id]!)","detail":"\#(bad ? details[id]!.1 : details[id]!.0)","action":"\#(state == "fix" ? action : "none")","value":""}"#
        }
        return #"{"version":1,"items":[\#(items.joined(separator: ","))]}"#
    }

    static func report(open: Set<String> = [], stop: String? = nil) -> SetupReport {
        try! JSONDecoder().decode(SetupReport.self, from: Data(json(open: open, stop: stop).utf8))
    }

    var open: Set<String>
    var failing: String?
    /// What every check answers, for a picture.
    var fixed: SetupReport?
    var ran: [String] = []
    init(open: Set<String>) { self.open = open }

    func check(game: URL?, environment: [String: String]) async -> SetupReport? { fixed ?? Self.report(open: open) }

    @MainActor func run(_ action: String, game: URL?, environment: [String: String], onLine: @escaping @MainActor (SetupLine) -> Void) async -> Bool {
        ran.append(action)
        let ok = action != failing
        let line = #"{"step":"Work","percent":\#(ok ? "100" : "null"),"left_s":null,"state":"\#(ok ? "done" : "failed")","detail":"\#(ok ? "" : "No internet.")","action":"none"}"#
        onLine(try! JSONDecoder().decode(SetupLine.self, from: Data(line.utf8)))
        if ok { open.remove(Self.actions.first { $0.1 == action }!.0) }
        return ok
    }

    @MainActor func cancel() {}
}

final class HomeStateTests: XCTestCase {
    /// Every mix of facts gives one state; every state one button, one sentence and one action, and all states are reached.
    func testEveryStateHasOneNextAction() {
        var reached: [HomeState] = []
        for bits in 0..<(1 << 12) {
            func bit(_ n: Int) -> Bool { bits & (1 << n) != 0 }
            for ready in [nil, false, true] as [Bool?] {
                let state = HomeState(.init(hasFolderPath: bit(0), folderReady: ready, hasVersion: bit(1), versionRuns: bit(2), lookingForVersions: bit(3),
                                            gettingVersion: bit(4), gameActive: bit(5), gameClosing: bit(6), gameHasWindow: bit(7), preparing: bit(8),
                                            needsPreparing: bit(9), updateReady: bit(10), lastRunFailed: bit(11)))
                if !reached.contains(state) { reached.append(state) }
                // Never a second game, and never a start that cannot work.
                if state.action == .play || state.action == .prepare {
                    XCTAssertTrue(bit(0) && ready == true && bit(1) && bit(2) && !bit(4) && !bit(5) && !bit(6) && !bit(8))
                }
            }
        }
        XCTAssertEqual(reached.count, HomeState.allCases.count)
        for state in HomeState.allCases {
            XCTAssertFalse(state.button.isEmpty)
            XCTAssertTrue(state.sentence.hasSuffix("."), state.sentence)
        }
    }

    func testTheUsualWay() {
        XCTAssertEqual(HomeState(.init()).action, .play)
        XCTAssertEqual(HomeState(.init(hasFolderPath: false)).action, .setUp)
        XCTAssertEqual(HomeState(.init(folderReady: false)).action, .chooseGame)
        XCTAssertEqual(HomeState(.init(hasVersion: false)).action, .setUp)
        XCTAssertEqual(HomeState(.init(needsPreparing: true)).action, .prepare)
        XCTAssertEqual(HomeState(.init(needsPreparing: true, updateReady: true)).action, .update)
        XCTAssertEqual(HomeState(.init(gameActive: true, gameHasWindow: true, updateReady: true)).action, .showGame)
    }
}

final class SetupFlowTests: XCTestCase {
    private func step(_ report: SetupReport?, welcomed: Bool = true, hasGame: Bool = true, seen: Bool = true) -> SetupStep {
        SetupStep.current(welcomed: welcomed, hasGame: hasGame, report: report, checkSeen: seen)
    }

    func testStepFollowsFromWhatIsMissing() {
        let all = Set(FakeSetup.actions.map(\.0))
        XCTAssertEqual(step(nil, welcomed: false), .welcome)
        XCTAssertEqual(step(nil, hasGame: false), .game)
        XCTAssertEqual(step(nil), .mac)
        XCTAssertEqual(step(FakeSetup.report(open: all)), .game)
        XCTAssertEqual(step(FakeSetup.report(open: all.subtracting(["game"]))), .mac)
        XCTAssertEqual(step(FakeSetup.report(open: ["converter", "prepare"]), seen: false), .mac)
        XCTAssertEqual(step(FakeSetup.report(open: ["converter", "prepare"])), .tools)
        XCTAssertEqual(step(FakeSetup.report(open: ["prepare"])), .prepare)
        XCTAssertEqual(step(FakeSetup.report()), .ready)
        XCTAssertEqual(step(FakeSetup.report(open: ["prepare"], stop: "chip")), .mac)
    }

    func testEveryScreenHasOneButton() {
        let reports = [nil, FakeSetup.report()] + FakeSetup.actions.map { FakeSetup.report(open: [$0.0]) } + [FakeSetup.report(stop: "chip")]
        for report in reports {
            for step in SetupStep.allCases {
                for bits in 0..<8 {
                    let button = SetupButton.of(step, report: report, checking: bits & 1 != 0, running: bits & 2 != 0, failed: bits & 4 != 0)
                    XCTAssertFalse(button.title.isEmpty)
                    if bits & 2 != 0 { XCTAssertEqual(button.act, .pause) }
                }
            }
        }
        // Where nothing can change, there is nothing to check again.
        func button(_ report: SetupReport?, canCheck: Bool = true) -> SetupButton {
            SetupButton.of(.mac, report: report, checking: false, running: false, failed: false, canCheck: canCheck)
        }
        XCTAssertEqual(button(FakeSetup.report(stop: "chip")).act, .close)
        XCTAssertEqual(button(nil, canCheck: false).act, .close)
        XCTAssertEqual(button(nil).act, .checkAgain)
    }

    /// From the first screen to Play with nothing but the button of each screen; a failure is said, and the same button goes on.
    @MainActor
    func testPressingTheButtonLeadsToTheEnd() async {
        let fake = FakeSetup(open: ["converter", "version", "prepare"])
        fake.failing = "install_version"
        let model = AppModel(settings: SettingsStore(persisting: false), setup: fake)
        XCTAssertTrue(model.showsSetup)
        XCTAssertEqual(model.setupStep, .welcome)
        model.act(.begin)
        XCTAssertEqual(model.setupStep, .game)
        model.settings.data.gameFolder = "/Games/Title"
        model.gameFolderChecked = ("/Games/Title", true)
        await model.checkSetup()

        var steps: [SetupStep] = []
        for _ in 0..<40 where model.setupStep != .ready {
            if steps.last != model.setupStep { steps.append(model.setupStep) }
            if model.setup.failure != nil {
                XCTAssertEqual(model.setup.failure, "No internet.")
                XCTAssertEqual(model.setupButton.title, "Try Again")
                fake.failing = nil
            }
            // A preparation asks about battery and space first; the test says yes.
            if model.setupStep == .prepare { await model.prepare() } else { model.act(model.setupButton.act) }
            repeat { try? await Task.sleep(for: .milliseconds(20)) } while [.wait, .pause].contains(model.setupButton.act)
        }
        XCTAssertEqual(steps, [.mac, .tools, .prepare])
        XCTAssertEqual(model.setupStep, .ready)
        XCTAssertEqual(fake.ran, ["get_converter", "install_version", "install_version", "prepare"])
        // Not pressed here: it would start the game.
        XCTAssertEqual(model.setupButton, SetupButton(title: "Play", act: .play))
        model.finishSetup()
        XCTAssertFalse(model.showsSetup)
    }

    func testAFailureNamesTheStepThatHelps() throws {
        let line = try JSONDecoder().decode(SetupLine.self, from: Data(#"{"step":"s","percent":null,"left_s":null,"state":"failed","detail":"Full.","action":"free_space"}"#.utf8))
        let report = FakeSetup.report(open: ["prepare"])
        let button = SetupButton.of(.prepare, report: report, checking: false, running: false, failed: true, help: line.action)
        XCTAssertEqual(button.title, "Make Space…")
        let again = SetupButton.of(.prepare, report: report, checking: false, running: false, failed: true, help: SetupItem.Action.none)
        XCTAssertEqual(again.title, "Try Again")
    }

    /// An older version prepares at its start: the window tells of preparing, with a way to stop, not of a game that starts.
    @MainActor
    func testPreparingAtTheStartShowsAsPreparing() {
        let model = AppModel(settings: SettingsStore(persisting: false))
        model.settings.data.gameFolder = "/Games/Title"
        model.runner.state = .starting
        XCTAssertEqual(model.homeState, .starting)
        model.runner.progress.fraction = 0.3
        XCTAssertEqual(model.homeState, .preparing)
        model.runner.state = .running
        XCTAssertEqual(model.homeState, .inGame)
    }

    @MainActor
    func testTakesTheFolderTheProgramFound() async {
        let fake = FakeSetup(open: [])
        fake.fixed = SetupReport(version: 1, items: [SetupItem(id: "game", state: .ok, title: "", detail: "", value: "/Games/Title/Inner")])
        let model = AppModel(settings: SettingsStore(persisting: false), setup: fake)
        model.settings.data.gameFolder = "/Games/Title"
        await model.checkSetup()
        XCTAssertEqual(model.settings.data.gameFolder, "/Games/Title/Inner")
    }

    /// A word or field this version does not know yet must not break the check.
    func testReadsAReportLeniently() throws {
        let text = #"{"version":1,"items":[{"id":"x","state":"fix","title":"X","detail":"d","action":"dance","value":null,"more":1}]}"#
        XCTAssertEqual(try JSONDecoder().decode(SetupReport.self, from: Data(text.utf8)).items.first?.action, SetupItem.Action.none)
    }

    func testTimeLeft() {
        XCTAssertNil(timeLeft(nil))
        XCTAssertEqual(timeLeft(20), "less than a minute left")
        XCTAssertEqual(timeLeft(60), "about 1 minute left")
        XCTAssertEqual(timeLeft(61), "about 2 minutes left")
        XCTAssertEqual(timeLeft(7200), "about 2 hours left")
        XCTAssertNil(RunProgress.left(fraction: 0.01, since: Date()))
        let now = Date()
        XCTAssertEqual(RunProgress.left(fraction: 0.25, since: now.addingTimeInterval(-100), now: now) ?? 0, 300, accuracy: 0.01)
    }

    func testWarnsBeforeALongPreparation() {
        XCTAssertEqual(PreparationWarnings.texts(onBattery: false, free: 50_000_000_000), [])
        XCTAssertEqual(PreparationWarnings.texts(onBattery: true, free: 5_000_000_000).count, 2)
        XCTAssertEqual(PreparationWarnings.texts(onBattery: false, free: nil), [])
    }

    func testFindsTheGameNearby() throws {
        let files = FileManager.default, root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("a/b/Game"), hidden = root.appendingPathComponent(".hidden")
        for folder in [game, hidden] {
            try files.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data().write(to: folder.appendingPathComponent("game_x_master.exe"))
        }
        XCTAssertEqual(GameFinder.find(in: [root]).map(\.lastPathComponent), ["Game"])
        XCTAssertEqual(GameFinder.find(in: [root], depth: 2), [])
    }
}

final class KeyMapTests: XCTestCase {
    private func keys(_ map: KeyMap?, _ what: String) -> String? {
        map?.keys(for: Control.table.flatMap(\.controls).first { $0.what == what }!)
    }

    /// This checkout is version 11: its keyboard presses a controller's buttons.
    func testReadsTheKeysOfThisVersion() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../..").standardizedFileURL
        let map = try XCTUnwrap(KeyMap.read(checkout: root, controls: nil))
        for control in Control.table.flatMap(\.controls) { XCTAssertNotNil(map.keys(for: control), control.what) }
        guard case .pad = map else { return }   // the other layout came with a later version
        XCTAssertEqual(keys(map, "Walk"), "W A S D")
        XCTAssertEqual(keys(map, "Look around"), "Mouse")
        XCTAssertEqual(keys(map, "Aim"), "Left click or Z")
        XCTAssertEqual(keys(map, "Shoot"), "Right click or C")
        XCTAssertEqual(keys(map, "Reload"), "Esc or Delete")
        XCTAssertEqual(keys(KeyMap.read(checkout: root, controls: nil, switches: ["BAREMETAL_MOUSE_LOOK": "0"]), "Look around"), "I J K L")
    }

    func testReadsAKeyMapAndThePlayersChanges() {
        let source = #"("forward", "W"), ("back", "S"), ("left", "A"), ("right", "D"), ("shoot", "MOUSE1"), ("crouch", "CTRL"), ("cover", "Q, MOUSE5"), ("jump", "SPACE")"#
        let map = KeyMap.actions(KeyMap.actions(source, own: "# shoot = F\njump = f, Mouse4 # both\ncrouch = none\nnothing = A"))
        XCTAssertEqual(keys(map, "Walk"), "W A S D")
        XCTAssertEqual(keys(map, "Look around"), "Mouse")
        XCTAssertEqual(keys(map, "Shoot"), "Left click")
        XCTAssertEqual(keys(map, "Take cover"), "Q or Mouse button 5")
        XCTAssertEqual(keys(map, "Jump or climb"), "F or Mouse button 4")
        XCTAssertEqual(keys(map, "Crouch"), "No key")
        XCTAssertNil(keys(map, "Map"))
        XCTAssertNil(KeyMap.read(checkout: URL(fileURLWithPath: "/nowhere"), controls: nil))
    }
}

final class StoryTests: XCTestCase {
    func testTellsHowItWent() {
        let world = (name: "in the world", value: "17.2 min, from 1.4 min on, 23512 real frames")
        func story(_ still: String, well: Bool = true) -> String {
            RunProgress.story([world, (name: "stood still over 1 s", value: still), (name: "GPU errors", value: "none")], started: true, well: well)
        }
        XCTAssertEqual(story("none"), "You played for 17 minutes, at about 23 fps (frames per second). There was no trouble.")
        XCTAssertTrue(story("4, together 9.1 s").hasSuffix("It stood still 4 times for longer than a second."))
        XCTAssertTrue(story("none", well: false).hasSuffix("Then the game closed by itself."))
        XCTAssertEqual(RunProgress.story([], started: false, well: false), "The game did not start.")
        XCTAssertEqual(RunProgress.story([], started: true, well: true), "The game is over.")
    }
}

final class HelpTests: XCTestCase {
    func testTakesNamesOut() {
        let names = HelpLog.Names(home: "/Users/kim", user: ["kim", "Kim Doe"], host: ["Kim's Mac", "kims-mac.local", "kims-mac"])
        let text = HelpLog.scrub("/Users/kim/Games /Users/other/x Kim Doe kim kimono on kims-mac.local (KIMS-MAC) at Kim's Mac", names: names)
        XCTAssertEqual(text, "<home>/Games <home>/x <name> <name> kimono on <computer> (<computer>) at <computer>")
        XCTAssertFalse(HelpLog.scrub(#"network name lookup blocked name="old-mac.lan" x"#, names: names).contains("old-mac"))
    }

    func testCutsALongLogInTheMiddle() {
        let lines = (0..<30_000).map(String.init)
        let text = HelpLog.text([("Log", lines), ("Empty", [])], names: .init(home: "/Users/kim", user: [], host: []))
        XCTAssertTrue(text.contains("9700 lines left out"))
        XCTAssertTrue(text.contains("\n29999\n"))
        XCTAssertFalse(text.contains("Empty"))
    }
}

final class BackupTests: XCTestCase {
    func testBackUpAndRestore() throws {
        let files = FileManager.default, root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game"), data = root.appendingPathComponent("Data"), library = root.appendingPathComponent("Backups")
        let save = data.appendingPathComponent("1234ABCD/saves/slot")
        try files.createDirectory(at: game, withIntermediateDirectories: true)
        try Data("<Game><TitleId>1234abcd</TitleId></Game>".utf8).write(to: game.appendingPathComponent("MicrosoftGame.config"))
        XCTAssertThrowsError(try SaveBackups.make(of: data, game: game, library: library))
        XCTAssertTrue(SaveBackups.list(in: library).isEmpty)

        try files.createDirectory(at: save.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("old".utf8).write(to: save)
        let first = try SaveBackups.make(of: data, game: game, library: library, now: Date(timeIntervalSince1970: 1_798_000_000))
        try Data("new".utf8).write(to: save)
        try SaveBackups.restore(first, to: data, game: game, library: library, now: Date(timeIntervalSince1970: 1_798_000_060))
        XCTAssertEqual(try String(contentsOf: save, encoding: .utf8), "old")

        // What was there is kept, and can be brought back.
        let list = SaveBackups.list(in: library)
        XCTAssertEqual(list.map(\.beforeRestore), [true, false])
        try SaveBackups.restore(list[0], to: data, game: game, library: library)
        XCTAssertEqual(try String(contentsOf: save, encoding: .utf8), "new")
    }
}

final class TextTests: XCTestCase {
    private var sources: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../Sources/BareMetalLauncher").standardizedFileURL
    }

    /// The pages a player sees without More Options use no word of ours.
    func testPlainWords() throws {
        let jargon = #/(?i)\b(commit|lift|lifting|shaders?|switch|switches|console|sdk|build|repository|branch|translate|translation)\b/#
        var texts = HomeState.allCases.flatMap { [$0.button, $0.sentence] } + SetupStep.allCases.flatMap { [$0.title, $0.text] }
        texts += Trouble.allCases.flatMap { [$0.title, $0.text] } + Control.table.flatMap { $0.controls.map(\.what) }
        for mac in [ChoicesTests.m1, ChoicesTests.m3, ChoicesTests.m4Pro, ChoicesTests.m5Pro] {
            texts += Preset.allCases.flatMap { [$0.title, $0.summary(rays: true), $0.summary(rays: false), $0.onThisMac(mac)] }
        }
        for name in ["SetupFlow", "SetupView", "HomeState", "HomeView", "HelpView", "ControlsView", "Keys", "MacState", "Backups"] {
            let source = try String(contentsOf: sources.appendingPathComponent(name + ".swift"), encoding: .utf8)
            for line in source.split(separator: "\n") where !line.trimmingCharacters(in: .whitespaces).hasPrefix("//") {
                // Words a person reads: a literal with a capital first, not a name in code.
                texts += line.matches(of: #/"([^"]*)"/#).map { String($0.1) }.filter { $0.first?.isUppercase == true && !$0.hasPrefix("BAREMETAL_") }
            }
        }
        XCTAssertGreaterThan(texts.count, 150)
        for text in texts { XCTAssertNil(text.firstMatch(of: jargon), text) }
    }

    /// An SF Symbol newer than macOS 14 would be an empty place.
    func testSymbolsAreThereInMacOS14() throws {
        let list = URL(fileURLWithPath: "/System/Library/CoreServices/CoreGlyphs.bundle/Contents/Resources/name_availability.plist")
        guard let data = try? Data(contentsOf: list),
              let plist = try PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
              let years = plist["symbols"] as? [String: String] else { throw XCTSkip("no list of symbols on this Mac") }
        var symbols = PadButton.allCases.flatMap { [$0.sign(playStation: true).symbol, $0.sign(playStation: false).symbol] }
        symbols += HomeState.allCases.map(\.symbol) + SetupStep.allCases.map(\.symbol) + Area.allCases.map(\.symbol)
        symbols += SettingsPage.allCases.map(\.symbol) + Preset.allCases.map(\.symbol) + Trouble.allCases.map(\.symbol) + Choices.table.map(\.symbol)
        for file in try FileManager.default.contentsOfDirectory(at: sources, includingPropertiesForKeys: nil) where file.pathExtension == "swift" {
            symbols += try String(contentsOf: file, encoding: .utf8).matches(of: #/system(?:Image|Name): "([^"]+)"/#).map { String($0.1) }
        }
        for symbol in Set(symbols) {
            let year = try XCTUnwrap(years[symbol], symbol)
            XCTAssertLessThanOrEqual(Double(year.prefix(4)) ?? 9999, 2023, symbol)
        }
    }
}
