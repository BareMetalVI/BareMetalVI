import Foundation
import Observation

// MARK: - What the bundled setup program says

/// One thing `baremetal-setup check --json` looked at. Its texts are ready to show.
struct SetupItem: Decodable, Identifiable, Equatable {
    enum State: String, Decodable { case ok, fix, stop }
    enum Action: String, Decodable {
        case none, chooseGame = "choose_game", openSettings = "open_settings", freeSpace = "free_space"
        case installTools = "install_tools", getConverter = "get_converter", installVersion = "install_version", prepare

        var button: String {
            switch self {
            case .none: "Check Again"
            case .chooseGame: "Choose Folder…"
            case .openSettings: "Open System Settings"
            case .freeSpace: "Make Space…"
            case .installTools, .installVersion: "Install"
            case .getConverter: "Get It from Apple"
            case .prepare: "Prepare the Game"
            }
        }
    }

    var id: String
    var state: State
    var title: String
    var detail: String
    var action: Action
    var value: String?

    init(id: String, state: State, title: String, detail: String, action: Action = .none, value: String? = nil) {
        (self.id, self.state, self.title, self.detail, self.action, self.value) = (id, state, title, detail, action, value)
    }

    private enum Keys: String, CodingKey { case id, state, title, detail, action, value }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: Keys.self)
        id = try c.decode(String.self, forKey: .id)
        state = try c.decode(State.self, forKey: .state)
        title = try c.decode(String.self, forKey: .title)
        detail = (try? c.decode(String.self, forKey: .detail)) ?? ""
        action = (try? c.decode(Action.self, forKey: .action)) ?? .none
        value = try? c.decode(String.self, forKey: .value)
    }
}

struct SetupReport: Decodable, Equatable {
    var version: Int
    var items: [SetupItem]
}

/// One line of `baremetal-setup run <action> --json`.
struct SetupLine: Decodable, Equatable {
    enum State: String, Decodable { case working, done, failed }
    var step: String
    var percent: Double?
    var left_s: Double?
    var state: State
    var detail: String?
    /// After a failure: the step that helps; none means the same step again.
    var action: SetupItem.Action?

    init(step: String, percent: Double? = nil, left_s: Double? = nil, state: State, detail: String? = nil, action: SetupItem.Action? = nil) {
        (self.step, self.percent, self.left_s, self.state, self.detail, self.action) = (step, percent, left_s, state, detail, action)
    }

    private enum Keys: String, CodingKey { case step, percent, left_s, state, detail, action }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: Keys.self)
        step = try c.decode(String.self, forKey: .step)
        percent = try c.decodeIfPresent(Double.self, forKey: .percent)
        left_s = try c.decodeIfPresent(Double.self, forKey: .left_s)
        state = try c.decode(State.self, forKey: .state)
        detail = try c.decodeIfPresent(String.self, forKey: .detail)
        // A word this launcher does not know is no reason to lose the line.
        action = try? c.decode(SetupItem.Action.self, forKey: .action)
    }
}

/// The bundled program (Setup.swift), or a stand-in in tests and pictures.
protocol SetupService: Sendable {
    func check(game: URL?, environment: [String: String]) async -> SetupReport?
    @MainActor func run(_ action: String, game: URL?, environment: [String: String],
                        onLine: @escaping @MainActor (SetupLine) -> Void) async -> Bool
    /// Stops the running action cleanly: the next call goes on from there.
    @MainActor func cancel()
}

enum SetupServices {
    /// The program inside the app; nil when the launcher was built without it (`swift run`).
    static var bundled: SetupService? {
        let setup = BundledSetup()
        return setup.program == nil ? nil : setup
    }
}

// MARK: - The guided setup

/// One screen of the first start. Which one is shown follows from what is still missing, so it goes on where it stopped.
enum SetupStep: Int, CaseIterable {
    case welcome, game, mac, tools, prepare, ready

    var symbol: String {
        switch self {
        case .welcome: "hand.wave"
        case .game: "folder"
        case .mac: "desktopcomputer"
        case .tools: "square.and.arrow.down"
        case .prepare: "gearshape.2"
        case .ready: "checkmark.circle"
        }
    }

    var title: String {
        switch self {
        case .welcome: "Welcome"
        case .game: "Where is your game?"
        case .mac: "Can your Mac play it?"
        case .tools: "Getting what the game needs"
        case .prepare: "Prepare the game"
        case .ready: "You are ready to play"
        }
    }

    var text: String {
        switch self {
        case .welcome: "This app plays your own copy of the game on your Mac. A few short steps, and you are ready. You can stop at any time and go on later."
        case .game: "Choose the folder with your copy of the game. You can also drag it from the Finder and drop it here. Nothing in it is changed."
        case .mac: "The app looks at what the game needs. This takes a few seconds."
        case .tools: "These parts are put in place once."
        case .prepare: "Your copy of the game is made ready for this Mac, once. You can use the Mac meanwhile."
        case .ready: "Press Play. The first time, the game needs 10 minutes or more until it appears, and the window stays dark. That is normal."
        }
    }

    /// The step in which an item is mended.
    static func of(_ item: SetupItem) -> SetupStep {
        switch item.action {
        case .chooseGame: .game
        case .installTools, .getConverter, .installVersion: .tools
        case .prepare: .prepare
        case .none, .openSettings, .freeSpace: .mac
        }
    }

    /// What has to be mended first in this step; nil when nothing has.
    func open(in report: SetupReport) -> SetupItem? {
        let items = report.items.filter { $0.state != .ok && Self.of($0) == self }
        return items.first { $0.state == .stop } ?? items.first
    }

    static func current(welcomed: Bool, hasGame: Bool, report: SetupReport?, checkSeen: Bool) -> SetupStep {
        if !welcomed { return .welcome }
        if !hasGame { return .game }
        guard let report else { return .mac }
        if report.items.contains(where: { $0.state == .stop }) { return .mac }
        for step in [SetupStep.game, .mac, .tools, .prepare] {
            if step.open(in: report) != nil { return step }
            if step == .mac, !checkSeen { return .mac }
        }
        return .ready
    }
}

/// The one button of a setup screen.
struct SetupButton: Equatable {
    enum Act: Equatable { case begin, chooseGame, checkAgain, goOn, fix(SetupItem), pause, play, close, wait }
    var title: String
    var act: Act

    static func of(_ step: SetupStep, report: SetupReport?, checking: Bool, running: Bool, failed: Bool,
                   help: SetupItem.Action? = nil, canCheck: Bool = true) -> SetupButton {
        if running { return .init(title: "Pause", act: .pause) }
        if checking { return .init(title: "Checking…", act: .wait) }
        switch step {
        case .welcome: return .init(title: "Get Started", act: .begin)
        case .game: return .init(title: "Choose Folder…", act: .chooseGame)
        case .ready: return .init(title: "Play", act: .play)
        case .mac, .tools, .prepare:
            // Checking again helps only where something can change.
            if !canCheck || report?.items.contains(where: { $0.state == .stop }) == true { return .init(title: "Close", act: .close) }
            guard let report else { return .init(title: "Check Again", act: .checkAgain) }
            guard let item = step.open(in: report) else { return .init(title: "Continue", act: .goOn) }
            if failed, let help, help != .none, help != item.action {
                return .init(title: help.button, act: .fix(SetupItem(id: help.rawValue, state: .fix, title: "", detail: "", action: help)))
            }
            return .init(title: failed ? "Try Again" : item.action.button, act: item.action == .none ? .checkAgain : .fix(item))
        }
    }
}

/// Runs the setup program and remembers what it said.
@MainActor @Observable
final class SetupModel {
    /// nil when the app came without the setup program.
    var service: SetupService?
    var report: SetupReport?
    var checking = false
    /// An action has ended and what is missing now is looked up: the button must not start it a second time.
    var settling = false
    /// The setup program did not answer.
    var noAnswer = false
    /// Its result was shown and Continue pressed.
    var checkSeen = false
    var running: SetupItem.Action?
    var line: SetupLine?
    var failure: String?
    /// The step that helps after the failure, as the program says.
    var help: SetupItem.Action?
    /// The lines behind `failure`, when a program of the step said any.
    var problem: StartFailure?
    private var paused = false

    /// The setup program writes everything a step says here (apps/baremetal-setup/src/job.rs).
    nonisolated static func log(of action: SetupItem.Action) -> URL { StartFailure.logs.appendingPathComponent("setup-\(action.rawValue).log") }

    init(service: SetupService? = nil) { self.service = service }

    func check(game: URL?, environment: [String: String] = [:]) async {
        guard !checking, running == nil else { return }
        checking = true
        report = await service?.check(game: game, environment: environment)
        noAnswer = report == nil
        checking = false
    }

    /// Returns whether the action ended well.
    func run(_ action: SetupItem.Action, game: URL?, environment: [String: String] = [:]) async -> Bool {
        guard running == nil, let service else { return false }
        (running, line, failure, problem, help, paused) = (action, nil, nil, nil, nil, false)
        let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleSystemSleepDisabled], reason: "Preparing the game")
        let ok = await service.run(action.rawValue, game: game, environment: environment) { [weak self] in self?.line = $0 }
        ProcessInfo.processInfo.endActivity(activity)
        if !ok, !paused {
            let said = line.flatMap { $0.state == .failed ? $0.detail : nil } ?? ""
            failure = said.isEmpty ? "This step did not finish. Check the internet connection, then try again." : said
            help = line?.action
            let log = Self.log(of: action), lines = StartFailure.read(log)
            if !lines.isEmpty { problem = StartFailure(reason: StartFailure.reason(lines + StartFailure.translatorLog(lines)), file: log) }
        }
        running = nil
        return ok
    }

    func pause() {
        guard running != nil else { return }
        paused = true
        service?.cancel()
    }
}

/// "about 12 minutes left", as the Finder says it; nil when it is not known.
func timeLeft(_ seconds: Double?) -> String? {
    guard let seconds, seconds.isFinite, seconds >= 0 else { return nil }
    if seconds < 60 { return "less than a minute left" }
    let minutes = Int((seconds / 60).rounded(.up))
    if minutes == 1 { return "about 1 minute left" }
    if minutes < 60 { return "about \(minutes) minutes left" }
    return minutes < 90 ? "about 1 hour left" : "about \(Int((Double(minutes) / 60).rounded())) hours left"
}
