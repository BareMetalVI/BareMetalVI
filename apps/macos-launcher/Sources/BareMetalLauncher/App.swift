import AppKit
import Observation
import SwiftUI
import UniformTypeIdentifiers

enum SettingsPage: String, CaseIterable, Identifiable {
    case picture, general, builds, runs, storage, switches
    var id: String { rawValue }
    var title: String {
        switch self {
        case .picture: "Picture and Sound"
        case .general: "General"
        case .builds: "Versions"
        case .runs: "History"
        case .storage: "Storage"
        case .switches: "Advanced"
        }
    }
    var symbol: String {
        switch self {
        case .picture: "display"
        case .general: "gearshape"
        case .builds: "shippingbox"
        case .runs: "clock.arrow.circlepath"
        case .storage: "internaldrive"
        case .switches: "wrench.and.screwdriver"
        }
    }
}

/// The areas of the main window.
enum Area: String, CaseIterable, Identifiable {
    case play, controls, saves, help
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var symbol: String {
        switch self {
        case .play: "play.circle"
        case .controls: "gamecontroller"
        case .saves: "clock.arrow.circlepath"
        case .help: "questionmark.circle"
        }
    }
}

@MainActor @Observable
final class AppModel {
    let settings: SettingsStore
    let firstRunDemo: Bool
    let builds = BuildStore()
    let runner = GameRunner()
    let storage = StorageStore()

    let setup: SetupModel
    let controllers = ControllerWatch()

    init(settings: SettingsStore? = nil, firstRunDemo: Bool = LaunchOptions.firstRunDemo, setup: SetupService? = nil) {
        self.setup = SetupModel(service: setup)
        self.firstRunDemo = firstRunDemo
        self.settings = settings ?? SettingsStore(persisting: !firstRunDemo)
    }
    var area: Area? = .play
    /// The page the Settings window shows, now or when it is opened next.
    var settingsPage = SettingsPage.picture
    /// Set to open the Settings window; the main window does it, which has the action.
    var opensSettings = false
    var showingSaves = false
    /// The versions on this Mac were looked up at least once.
    var knowsBuilds = false
    var saveMessage: String?
    var switches: [SwitchInfo] = []
    var art = GameArt.empty

    var selectedBuild: BuildInfo? {
        let built = builds.builtBuilds
        return built.first { $0.id == settings.data.selectedBuild } ?? built.first
    }

    /// The version being fetched and built from the main screen.
    var gettingChannel: Channel?

    /// The launcher's own checkout of the branch, else a clone of the player that stands on it.
    func build(for channel: Channel) -> BuildInfo? {
        let own = settings.worktreeRoot.appendingPathComponent(channel.source.slug).standardizedFileURL.path
        let built = builds.builtBuilds
        return built.first { $0.path.standardizedFileURL.path == own } ?? built.first { $0.branch == channel.rawValue }
    }

    /// The version that Play starts; nil for any other build.
    var channel: Channel? { Channel.allCases.first { channel in selectedBuild.map { $0.id == build(for: channel)?.id } ?? false } }

    /// Switches to the version, and gets it first when it is not on this Mac.
    func use(_ channel: Channel) {
        if let build = build(for: channel) { settings.data.selectedBuild = build.id } else { getNewest(channel) }
    }

    func getNewest(_ channel: Channel) {
        guard builds.job == nil, !runner.isActive, !firstRunDemo else { return }
        gettingChannel = channel
        builds.build(channel.source, repository: settings.repository, worktreeRoot: settings.worktreeRoot,
                     jobs: settings.data.buildJobs, converter: settings.data.switchValues["BAREMETAL_MSC_DYLIB"]) { [weak self] in
            guard let self else { return }
            // After a failure the build that was chosen stays.
            if !builds.jobFailed, let build = build(for: channel) { settings.data.selectedBuild = build.id }
            gettingChannel = nil
            loadSwitches()
            if builds.jobFailed { return }
            updateReady = false
            Notifier.tell("The newest version is ready", "Open the launcher to play.")
        }
    }

    func refreshBuilds() async {
        await builds.refresh(repository: settings.repository, worktreeRoot: settings.worktreeRoot)
        knowsBuilds = true
        loadSwitches()
    }

    /// The switch list of the selected build's checkout, else of the repository.
    func loadSwitches() {
        let source = selectedBuild?.path ?? settings.repository
        switches = SwitchCatalog.load(from: source)
        loadKeys()
    }

    /// Replaced in tests and pictures, to show another Mac.
    var mac = Mac.current

    /// The names the selected build's registry lacks (none when its list could not be read).
    func missingSwitches<S: Sequence>(_ names: S) -> [String] where S.Element == String {
        guard !switches.isEmpty else { return [] }
        let known = Set(switches.map(\.name))
        return names.filter { !known.contains($0) }.sorted()
    }

    var recommended: (preset: Preset, reason: String) { Preset.recommended(for: mac) }
    var preset: Preset { settings.data.preset ?? recommended.preset }

    /// The context without picks: `Choices.resolve` fills those in.
    var choiceContext: ChoiceContext {
        ChoiceContext(mac: mac, hasHardwareRays: selectedBuild?.hasHardwareRays ?? true,
                      allowsSeriesX: settings.data.switchValues[ConsoleModel.lowMemoryOverride] == "1",
                      knownSwitches: Set(switches.map(\.name)),
                      knowsMacBookSize: switches.contains { $0.name == "BAREMETAL_OUTPUT" && $0.purpose.contains("3456x2160") })
    }

    /// What a start uses now.
    var picks: [Choice.ID: String] {
        var wanted = settings.data.picks
        if preset != .custom { wanted.merge(preset.picks(for: mac)) { _, own in own } }
        return Choices.resolve(wanted, choiceContext)
    }

    func blocked(_ option: ChoiceOption) -> String? {
        var context = choiceContext
        context.picks = picks
        return Choices.blocked(option, context)
    }

    func choose(_ preset: Preset) {
        // Custom starts from what is on the screen.
        if preset == .custom { settings.data.picks = picks }
        settings.data.preset = preset
    }

    func pick(_ option: String, for choice: Choice) {
        guard picks[choice.id] != option else { return }
        if choice.inPreset { choose(.custom) }
        settings.data.picks[choice.id] = option
    }

    /// Options and switches of the next start; the Switches page wins over the choices.
    var launchPlan: (arguments: [String], switches: [String: String]) {
        var plan = Choices.launch(picks, choiceContext)
        plan.switches.merge(settings.data.switchValues) { _, own in own }
        for name in missingSwitches(plan.switches.keys) { plan.switches[name] = nil }
        return plan
    }

    /// Replaced in tests and pictures.
    var fsr4Places = Fsr4.places

    var knowsFsr4: Bool { choiceContext.knownSwitches.contains("BAREMETAL_FSR4") }

    /// What FSR 4 does in the next start; looks for the app anew each time.
    var fsr4State: Fsr4.State {
        let plan = launchPlan
        return Fsr4.state(arguments: plan.arguments, switches: plan.switches, mac: mac,
                         installed: Fsr4.installed(in: fsr4Places), gaveUp: Fsr4.gaveUp(cache: settings.cacheDirectory))
    }

    /// Why the next start takes long; nil when it does not.
    var longStart: LongStart? {
        guard let build = selectedBuild, !firstRunDemo else { return nil }
        let plan = launchPlan
        let translate = LongStart.translation(switches: plan.switches, rays: plan.arguments.contains("--hardware-rays"),
                                              root: Shell.supportDirectory.appendingPathComponent("lift"), reuses: build.reusesTranslation)
        let seen = settings.history.contains {
            $0.reachedWorld == true && $0.commit == build.commit
                && ($0.arguments ?? []).contains("--hardware-rays") == plan.arguments.contains("--hardware-rays")
                && $0.switches["BAREMETAL_BVH_BUILDER"] == plan.switches["BAREMETAL_BVH_BUILDER"] // other shaders without rays
        }
        return translate != nil || !seen ? LongStart(translate: translate != nil, shaders: !seen, small: translate == .size) : nil
    }
    var showingLongStart = false
    var showingFailure = false
    /// What stopped the last start or preparation before the title.
    var startFailure: StartFailure? { setup.problem ?? runner.failure }
    /// Said before a long preparation; not empty while the question is open.
    var warnings: [String] = []
    var updateReady = false
    /// The keyboard of the chosen version; nil when there is none yet.
    var keyMap: KeyMap?
    /// Folders found by "Look for It"; nil before it was pressed.
    var foundGames: [URL]?
    var searching = false
    var backups: [SaveBackup] = []
    var backupMessage: String?

    var theme: Theme {
        LaunchOptions.value("--theme").map(Theme.named) ?? .dusk
    }

    /// Whether the game folder holds an executable; checked off the main thread, because the
    /// first read of a protected folder (Downloads, Desktop) waits on macOS's permission prompt.
    var gameFolderChecked: (path: String, hasExecutable: Bool)?
    /// Why the chosen folder cannot be read, when it is there.
    var gameFolderProblem: String?
    /// Which copy of the game it is; nil until it is read.
    var title: TitleFile?
    var isCheckingSelection = false
    var selectionMessage: String?
    var demoSetupComplete = false

    var needsGameFolder: Bool { gameFolderReady != true }

    var gameFolderMessage: String? {
        selectionMessage ?? (gameFolderReady == false ? gameFolderProblem ?? "The game is not in this folder any more. Choose it again." : nil)
    }

    nonisolated static func hasExecutable(_ folder: URL) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: [.isRegularFileKey]
        )) ?? []
        return files.contains(where: isGameFile)
    }

    nonisolated static func isGameFile(_ url: URL) -> Bool {
        // Match the case-insensitive game executable pattern in tools/macos/run-native.sh.
        let name = url.lastPathComponent.lowercased()
        return name.hasPrefix("game_") && name.hasSuffix("master.exe") &&
            (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
    }

    func chooseGameFolder() {
        guard !isCheckingSelection,
              let folder = Panels.chooseFolder(message: "Choose the folder with your copy of the game.", start: settings.gameFolder)
        else { return }
        Task { await selectGameFolder(folder) }
    }

    func selectGameFolder(_ folder: URL) async {
        guard !isCheckingSelection else { return }
        selectionMessage = nil
        isCheckingSelection = true
        defer { isCheckingSelection = false }
        // The folder around it, or the game's own file, is meant as well.
        let start = Self.isGameFile(folder) ? folder.deletingLastPathComponent() : folder
        let found = await Task.detached(operation: { GameFinder.find(in: [start], depth: 2) }).value
        if found.count > 1 {
            foundGames = found
            selectionMessage = "This folder holds more than one copy of the game. Choose the folder of the one you want to play."
            return
        }
        guard let folder = found.first else {
            selectionMessage = "The game is not in this folder. Choose the one that holds the files of your copy."
            return
        }
        settings.data.gameFolder = folder.path
        gameFolderChecked = (folder.path, true)
    }

    func checkGameFolder() async {
        guard let folder = settings.gameFolder else { gameFolderChecked = nil; return }
        let (found, refused) = await Task.detached {
            let found = Self.hasExecutable(folder)
            return (found, found ? nil : StartFailure.unreadable(in: folder))
        }.value
        guard !Task.isCancelled, folder == settings.gameFolder else { return }
        gameFolderProblem = refused.flatMap { StartFailure.cause([$0], game: folder.path, free: nil) { FileManager.default.fileExists(atPath: $0) } }
        gameFolderChecked = (folder.path, found)
        title = nil
        guard found else { return }
        let read = await Task.detached { TitleFile.read(in: folder) }.value
        if folder == settings.gameFolder { title = read }
    }

    var gameFolderReady: Bool? {
        guard let checked = gameFolderChecked, checked.path == settings.data.gameFolder else { return nil }
        return checked.hasExecutable
    }

    func loadArt() async {
        let gameFolderPath = settings.data.gameFolder
        let style = settings.data.backgroundStyle
        let customPath = settings.data.backgroundImage
        let customURL = customPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let loaded = await GameArt.load(gameFolder: settings.gameFolder, style: style, customImage: customURL)
        guard !Task.isCancelled,
              settings.data.gameFolder == gameFolderPath,
              settings.data.backgroundStyle == style,
              settings.data.backgroundImage == customPath else { return }
        art = loaded
    }

    /// Whether Play can start the chosen version.
    var canLaunch: Bool { !needsGameFolder && (firstRunDemo || selectedBuild?.isRunnable == true) }

    func openSaves() {
        saveMessage = nil
        area = .saves
        showingSaves = true
    }

    func openSettings(_ page: SettingsPage) {
        settingsPage = page
        opensSettings = true
    }

    @discardableResult
    func addSave(name: String, folder: URL) -> Bool {
        guard !runner.isActive, let gameFolder = settings.gameFolder else { return false }
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return false }
        var path = folder.resolvingSymlinksInPath().standardizedFileURL.path
        if settings.data.saveProfiles.contains(where: { $0.path == path }) {
            saveMessage = "This folder is already in your saves."
            return false
        }
        if SaveDirectory.isSlot(folder) {
            do {
                path = try SaveDirectory.importSlot(folder, game: gameFolder,
                                                    library: Shell.supportDirectory.appendingPathComponent("Imported Saves")).path
            } catch {
                saveMessage = error.localizedDescription
                return false
            }
        } else if let problem = SaveDirectory.problem(at: folder, gameFolder: gameFolder) {
            saveMessage = problem
            return false
        }
        let profile = SaveProfile(name: name, path: path)
        var updated = settings.data
        updated.saveProfiles.append(profile)
        updated.selectedSaveID = profile.id
        settings.data = updated
        saveMessage = nil
        return true
    }

    func selectSave(_ profile: SaveProfile?) {
        guard !runner.isActive else { return }
        settings.data.selectedSaveID = profile?.id
        saveMessage = nil
    }

    /// Play: a long start is explained first.
    func play() {
        if canLaunch, !runner.isActive, longStart != nil { showingLongStart = true } else { launch() }
    }

    func launch() {
        guard !needsGameFolder, !runner.isActive else { return }
        if firstRunDemo {
            demoSetupComplete = true
            return
        }
        guard canLaunch, let build = selectedBuild, let folder = settings.gameFolder else { return }
        if let save = settings.selectedSaveProfile?.folder,
           let problem = SaveDirectory.problem(at: save, gameFolder: folder) {
            openSaves()
            saveMessage = problem
            return
        }
        saveMessage = nil
        let data = settings.data
        let plan = launchPlan
        // The window mode lives in the runtime's own settings, which run-native.sh reads.
        let runtimeSettings = Shell.runtimeSettingsDirectory
        try? FileManager.default.createDirectory(at: runtimeSettings, withIntermediateDirectories: true)
        try? (picks[.window] ?? "windowed").write(to: runtimeSettings.appendingPathComponent("WindowMode"), atomically: true, encoding: .utf8)
        let start = GameRunner.Launch(
            build: build, gameFolder: folder, arguments: plan.arguments,
            switches: plan.switches, presetName: preset.title,
            protectGameFolder: data.protectGameFolder,
            captureEvery: data.captureWindow ? data.captureEvery : nil,
            dataDirectory: data.dataDirectory.map { URL(fileURLWithPath: $0) },
            cacheDirectory: data.cacheDirectory.map { URL(fileURLWithPath: $0) },
            saveProfile: settings.selectedSaveProfile)
        setup.problem = nil
        Task {
            // Off the main thread: macOS may ask here whether the launcher may read that drive.
            let refused = await Task.detached { StartFailure.unreadable(in: folder) }.value
            if let refused { runner.refuse(refused, game: folder) } else { runner.launch(start, store: settings) }
        }
    }

    /// Test hook: `--autoplay <seconds>` presses Play once the launcher is ready and Stop after
    /// that many seconds, through the same calls as the buttons.
    func autoplay() async {
        guard let seconds = LaunchOptions.value("--autoplay").flatMap(Double.init) else { return }
        for _ in 0..<60 where !canLaunch { try? await Task.sleep(for: .seconds(1)) }
        launch()
        try? await Task.sleep(for: .seconds(seconds))
        runner.stop()
    }

    func applyAppearance() {
        switch LaunchOptions.value("--appearance") {
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        default: NSApp.appearance = nil // as the Mac is set
        }
    }
}

@main
struct LauncherApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = AppModel(setup: SetupServices.bundled)

    var body: some Scene {
        Window("BareMetalVI Launcher", id: "main") {
            RootView()
                .environment(model)
                .frame(minWidth: 960, minHeight: 620)
                .task {
                    delegate.model = model
                    model.applyAppearance()
                    model.controllers.start()
                    guard !model.firstRunDemo else { return }
                    if let page = LaunchOptions.value("--page") {
                        if let page = SettingsPage(rawValue: page) { model.openSettings(page) } else { model.area = Area(rawValue: page) }
                    }
                    await model.refreshBuilds()
                    await model.lookForUpdate()
                    await model.autoplay()
                }
        }
        .windowToolbarStyle(.unified(showsTitle: false))
        .defaultSize(width: 1200, height: 760)
        .commands { LauncherCommands(model: model) }

        Settings {
            SettingsWindow().environment(model).environment(\.theme, model.theme)
        }
    }
}

struct LauncherCommands: Commands {
    var model: AppModel

    var body: some Commands {
        CommandGroup(replacing: .newItem) {
            Button("Choose Game Folder…") { model.chooseGameFolder() }
                .keyboardShortcut("o")
                .disabled(model.runner.isActive)
            Button("Set Up Again…") { model.beginSetup() }
                .disabled(model.runner.isActive)
        }
        CommandMenu("Game") {
            let state = model.homeState
            Button(state.button) { model.act() }
                .keyboardShortcut(.return)
                .disabled(state.action == .wait || model.showsSetup)
            Button("Close the Game") { model.runner.stop() }
                .keyboardShortcut(".")
                .disabled(!model.runner.isActive || model.runner.state == .stopping)
            Divider()
            Button("Look for Updates") { Task { await model.lookForUpdate() } }
                .disabled(model.builds.job != nil)
        }
        SidebarCommands()
        CommandGroup(after: .sidebar) {
            ForEach(Array(Area.allCases.enumerated()), id: \.element) { index, area in
                Button(area.title) { model.area = area }.keyboardShortcut(KeyEquivalent(Character("\(index + 1)")))
            }
            Divider()
        }
        CommandGroup(replacing: .help) {
            Button("BareMetalVI Launcher Help") { model.area = .help }.keyboardShortcut("?")
            Button("Controls") { model.area = .controls }
        }
    }
}

/// Test hooks: `--page <name>` opens a Settings page or an area of the window, `--theme <id>` and `--appearance
/// light|dark` force the look (for screenshots), `--autoplay <seconds>` runs once.
enum LaunchOptions {
    static func value(_ flag: String) -> String? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }
    static var firstRunDemo: Bool {
        CommandLine.arguments.contains("--first-run-demo") ||
            Bundle.main.object(forInfoDictionaryKey: "BareMetalFirstRunDemo") as? Bool == true
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var model: AppModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        // A bare SwiftPM executable starts as a background process: make it a regular app.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Closing the window never stops work: the app stays in the Dock until it is done.
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { model?.isBusy != true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let model, model.isBusy else { return .terminateNow }
        let playing = model.homeState == .inGame
        let alert = NSAlert()
        alert.messageText = playing ? "The game is still running." : "The game is not ready yet."
        alert.informativeText = playing ? "Save in the game first. Quitting closes the game too." : "If you quit now, it goes on where it stopped the next time."
        alert.addButton(withTitle: playing ? "Keep Playing" : "Keep Going")
        alert.addButton(withTitle: playing ? "Close the Game and Quit" : "Quit")
        guard alert.runModal() == .alertSecondButtonReturn else { return .terminateCancel }
        model.stopWork()
        Task {
            while model.isBusy { try? await Task.sleep(for: .milliseconds(200)) }
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

struct RootView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openSettings) private var openSettings

    private struct ArtKey: Equatable {
        var gameFolder: String?
        var backgroundStyle: BackdropStyle
        var backgroundImage: String?
    }

    var body: some View {
        @Bindable var model = model
        Group {
            if model.showsSetup { SetupView() } else { MainView() }
        }
        .environment(\.theme, model.theme)
        .sheet(isPresented: $model.showingSaves) { SavesView().environment(model) }
        .sheet(isPresented: $model.showingLongStart) {
            if let start = model.longStart {
                LongStartView(start: start, title: model.title) { model.showingLongStart = false; model.launch() } cancel: { model.showingLongStart = false }
            }
        }
        .sheet(isPresented: $model.showingFailure) {
            if let failure = model.startFailure { StartFailureSheet(failure: failure) { model.showingFailure = false }.environment(model) }
        }
        .alert("BareMetalVI can’t start yet", isPresented: Binding(
            get: { model.runner.previousSessionPID != nil },
            set: { if !$0 { model.runner.previousSessionPID = nil } }
        ), presenting: model.runner.previousSessionPID) { _ in
            Button("OK", role: .cancel) {}
        } message: { pid in
            Text("A previous BareMetalVI session (PID \(pid)) is still present and may be holding GPU memory. Quit it normally, wait a few seconds, then try again. If it stays in this state, restart your Mac.")
        }
        .alert("Prepare now?", isPresented: Binding(get: { !model.warnings.isEmpty }, set: { if !$0 { model.warnings = [] } })) {
            Button("Not Now", role: .cancel) {}
            Button("Prepare Anyway") { Task { await model.prepare() } }
        } message: {
            Text(model.warnings.joined(separator: " "))
        }
        .alert("Setup complete", isPresented: $model.demoSetupComplete) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("The folder is selected and Play is ready. This demo leaves the game closed.")
        }
        .task(id: model.settings.data.gameFolder) { await model.checkGameFolder() }
        .task(id: ArtKey(
            gameFolder: model.settings.data.gameFolder,
            backgroundStyle: model.settings.data.backgroundStyle,
            backgroundImage: model.settings.data.backgroundImage
        )) { await model.loadArt() }
        .onChange(of: model.settings.data.selectedBuild) { model.loadSwitches() }
        .onChange(of: model.opensSettings, initial: true) {
            if model.opensSettings { openSettings(); model.opensSettings = false }
        }
    }
}

/// More options: every choice and every tester and developer control, one pane at a time.
struct SettingsWindow: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        TabView(selection: $model.settingsPage) {
            ForEach(SettingsPage.allCases) { page in
                SettingsPane(page: page).tabItem { Label(page.title, systemImage: page.symbol) }.tag(page)
            }
        }
        .frame(width: 960, height: 640)
    }
}

struct SettingsPane: View {
    var page: SettingsPage

    var body: some View {
        switch page {
        case .picture: ChoicesView()
        case .general: GeneralView()
        case .builds: BuildsView()
        case .switches: SwitchesView()
        case .storage: StorageView()
        case .runs: RunsView()
        }
    }
}

// MARK: - Shared pieces

struct PathRow: View {
    var title: String
    var symbol: String
    var path: String?
    var placeholder: String
    var choose: () -> Void
    var reveal: (() -> Void)? = nil

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
                .frame(width: 18)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .medium))
                Text(path ?? placeholder)
                    .font(.system(size: 11.5, design: path == nil ? .default : .monospaced))
                    .foregroundStyle(path == nil ? .tertiary : .secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(path ?? placeholder)
            }
            Spacer(minLength: 10)
            if let reveal {
                Button("Show", systemImage: "folder", action: reveal)
                    .labelStyle(.iconOnly)
                    .help("Show in Finder")
            }
            Button("Choose…", action: choose)
        }
    }
}

enum Panels {
    @MainActor static func chooseFolder(message: String, start: URL? = nil) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.message = message
        panel.directoryURL = start
        return panel.runModal() == .OK ? panel.url : nil
    }

    @MainActor static func chooseImage(message: String, start: URL? = nil) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.image]
        panel.message = message
        panel.directoryURL = start
        return panel.runModal() == .OK ? panel.url : nil
    }

    @MainActor static func reveal(_ url: URL) {
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }
}

struct LogView: View {
    @Environment(\.colorScheme) private var colorScheme
    var lines: [String]
    var minHeight: CGFloat = 160
    /// Inside another scroll view: without it the box grows as long as its text, and its end cannot be reached.
    var height: CGFloat?
    var limit = 800
    var opensAtEnd = true

    var body: some View {
        let isDark = colorScheme == .dark
        let ink: Color = isDark ? Color.white.opacity(0.84) : Color.primary
        let fill: Color = isDark ? Color(hex: 0x0F1015) : Color(nsColor: .textBackgroundColor)
        let border: Color = isDark ? Color.white.opacity(0.08) : Color.black.opacity(0.10)
        let shape = RoundedRectangle(cornerRadius: 8, style: .continuous)

        ScrollViewReader { proxy in
            ScrollView([.vertical, .horizontal]) {
                LazyVStack(alignment: .leading, spacing: 1) {
                    ForEach(Array(lines.suffix(limit).enumerated()), id: \.offset) { index, line in
                        Text(line.isEmpty ? " " : line)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(ink)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: true, vertical: false)
                            .id(index)
                    }
                }
                .padding(10)
            }
            .defaultScrollAnchor(opensAtEnd ? .bottomLeading : .topLeading)
            .frame(minHeight: height ?? minHeight, maxHeight: height)
            .background(fill, in: shape)
            .overlay(shape.strokeBorder(border, lineWidth: 1))
            .onChange(of: lines.count) {
                proxy.scrollTo(min(lines.count, limit) - 1, anchor: .bottomLeading)
            }
        }
    }
}

extension Date {
    var shortText: String { formatted(date: .abbreviated, time: .shortened) }
}

/// An inset selectable list in the accent colour of the Mac.
struct ThemedList<Item: Identifiable, Row: View>: View where Item.ID: Hashable {
    @Environment(\.colorScheme) private var colorScheme
    var items: [Item]
    @Binding var selection: Item.ID?
    var bordered = false
    @ViewBuilder var row: (Item) -> Row

    var body: some View {
        ScrollView {
            LazyVStack(spacing: 2) {
                ForEach(items) { item in
                    let selected = item.id == selection
                    row(item)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(
                            selected ? Color.accentColor.opacity(colorScheme == .dark ? 0.30 : 0.16) : .clear,
                            in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture { selection = item.id }
                        .accessibilityElement(children: .combine)
                        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
                        .accessibilityAction { selection = item.id }
                }
            }
            .padding(6)
        }
        .background {
            if bordered {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(colorScheme == .dark ? Color.black.opacity(0.22) : Color(nsColor: .textBackgroundColor))
            }
        }
        .overlay {
            if bordered {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.09), lineWidth: 1)
            }
        }
    }
}
