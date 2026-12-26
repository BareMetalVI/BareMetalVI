import AppKit
import Observation
import SwiftUI
import UniformTypeIdentifiers

enum SettingsPage: String, CaseIterable, Identifiable {
    case general, builds, switches, storage, runs
    var id: String { rawValue }
    var title: String {
        switch self {
        case .general: "General"
        case .builds: "Builds"
        case .switches: "Switches"
        case .storage: "Saves and cache"
        case .runs: "Runs"
        }
    }
    var symbol: String {
        switch self {
        case .general: "slider.horizontal.3"
        case .builds: "hammer"
        case .switches: "switch.2"
        case .storage: "externaldrive"
        case .runs: "clock.arrow.circlepath"
        }
    }
}

struct LaunchProblem: Equatable {
    var text: String
    var page: SettingsPage?
}

@MainActor @Observable
final class AppModel {
    let settings: SettingsStore
    let firstRunDemo: Bool
    let builds = BuildStore()
    let runner = GameRunner()
    let storage = StorageStore()

    init(settings: SettingsStore? = nil, firstRunDemo: Bool = LaunchOptions.firstRunDemo) {
        self.firstRunDemo = firstRunDemo
        self.settings = settings ?? SettingsStore(persisting: !firstRunDemo)
    }
    /// The open Settings page; nil when the sheet is closed.
    var settingsPage: SettingsPage?
    var showingSaves = false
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
        }
    }

    func refreshBuilds() async {
        await builds.refresh(repository: settings.repository, worktreeRoot: settings.worktreeRoot)
        loadSwitches()
    }

    /// The switch list of the selected build's checkout, else of the repository.
    func loadSwitches() {
        let source = selectedBuild?.path ?? settings.repository
        switches = SwitchCatalog.load(from: source)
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
                      knownSwitches: Set(switches.map(\.name)))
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

    /// Why the next start takes long; nil when it does not.
    var longStart: LongStart? {
        guard let build = selectedBuild, !firstRunDemo else { return nil }
        let plan = launchPlan
        let translate = !LongStart.isTranslated(switches: plan.switches, rays: plan.arguments.contains("--hardware-rays"),
                                                root: Shell.supportDirectory.appendingPathComponent("lift"))
        let seen = settings.history.contains {
            $0.reachedWorld == true && $0.commit == build.commit
                && ($0.arguments ?? []).contains("--hardware-rays") == plan.arguments.contains("--hardware-rays")
                && $0.switches["BAREMETAL_BVH_BUILDER"] == plan.switches["BAREMETAL_BVH_BUILDER"] // other shaders without rays
        }
        return translate || !seen ? LongStart(translate: translate, shaders: !seen) : nil
    }
    var showingLongStart = false

    var theme: Theme { Theme.named(LaunchOptions.value("--theme") ?? settings.data.theme) }

    /// Whether the game folder holds an executable; checked off the main thread, because the
    /// first read of a protected folder (Downloads, Desktop) waits on macOS's permission prompt.
    var gameFolderChecked: (path: String, hasExecutable: Bool)?
    var isCheckingSelection = false
    var selectionMessage: String?
    var demoSetupComplete = false

    var needsGameFolder: Bool { gameFolderReady != true }

    var gameFolderMessage: String? {
        selectionMessage ?? (gameFolderReady == false ? "Choose the folder that contains the game executable." : nil)
    }

    nonisolated static func hasExecutable(_ folder: URL) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: [.isRegularFileKey]
        )) ?? []
        return files.contains { url in
            // Match the case-insensitive game executable pattern in tools/macos/run-native.sh.
            let name = url.lastPathComponent.lowercased()
            return name.hasPrefix("game_") && name.hasSuffix("master.exe") &&
                (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        }
    }

    func chooseGameFolder() {
        guard !isCheckingSelection,
              let folder = Panels.chooseFolder(message: "Choose your game folder.", start: settings.gameFolder)
        else { return }
        Task { await selectGameFolder(folder) }
    }

    func selectGameFolder(_ folder: URL) async {
        guard !isCheckingSelection else { return }
        selectionMessage = nil
        isCheckingSelection = true
        defer { isCheckingSelection = false }
        guard await Task.detached(operation: { Self.hasExecutable(folder) }).value else {
            selectionMessage = "Choose the folder that contains the game executable."
            return
        }
        settings.data.gameFolder = folder.path
        gameFolderChecked = (folder.path, true)
    }

    func checkGameFolder() async {
        guard let folder = settings.gameFolder else { gameFolderChecked = nil; return }
        let found = await Task.detached { Self.hasExecutable(folder) }.value
        guard !Task.isCancelled, folder == settings.gameFolder else { return }
        gameFolderChecked = (folder.path, found)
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

    var launchProblem: LaunchProblem? {
        if firstRunDemo { return nil }
        guard !needsGameFolder else { return nil }
        guard let build = selectedBuild else {
            return LaunchProblem(text: builds.loading ? "Looking for builds…" : "No version on this Mac yet. Choose Main or Beta above.", page: builds.loading ? nil : .builds)
        }
        if !build.isRunnable {
            return LaunchProblem(text: build.sourceSupportsArm64 ? "This build has no arm64 binary." :
                                    "This checkout predates the arm64 path: choose a newer build.",
                                 page: .builds)
        }
        return nil
    }

    func openSaves() {
        saveMessage = nil
        showingSaves = true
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
        if launchProblem == nil, !needsGameFolder, !runner.isActive, longStart != nil { showingLongStart = true } else { launch() }
    }

    func launch() {
        guard !needsGameFolder, !runner.isActive else { return }
        if firstRunDemo {
            demoSetupComplete = true
            return
        }
        guard launchProblem == nil, let build = selectedBuild, let folder = settings.gameFolder else { return }
        if let save = settings.selectedSaveProfile?.folder,
           let problem = SaveDirectory.problem(at: save, gameFolder: folder) {
            saveMessage = problem
            showingSaves = true
            return
        }
        saveMessage = nil
        let data = settings.data
        let plan = launchPlan
        // The window mode lives in the runtime's own settings, which run-native.sh reads.
        let runtimeSettings = Shell.runtimeSettingsDirectory
        try? FileManager.default.createDirectory(at: runtimeSettings, withIntermediateDirectories: true)
        try? (picks[.window] ?? "windowed").write(to: runtimeSettings.appendingPathComponent("WindowMode"), atomically: true, encoding: .utf8)
        runner.launch(.init(
            build: build, gameFolder: folder, arguments: plan.arguments,
            switches: plan.switches, presetName: preset.title,
            protectGameFolder: data.protectGameFolder,
            captureEvery: data.captureWindow ? data.captureEvery : nil,
            dataDirectory: data.dataDirectory.map { URL(fileURLWithPath: $0) },
            cacheDirectory: data.cacheDirectory.map { URL(fileURLWithPath: $0) },
            saveProfile: settings.selectedSaveProfile), store: settings)
    }

    /// Test hook: `--autoplay <seconds>` presses Play once the launcher is ready and Stop after
    /// that many seconds, through the same calls as the buttons.
    func autoplay() async {
        guard let seconds = LaunchOptions.value("--autoplay").flatMap(Double.init) else { return }
        for _ in 0..<60 where needsGameFolder || launchProblem != nil { try? await Task.sleep(for: .seconds(1)) }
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
    @State private var model = AppModel()

    var body: some Scene {
        Window("BareMetalVI Launcher", id: "main") {
            RootView()
                .environment(model)
                .frame(minWidth: 1100, minHeight: 700)
                .task {
                    model.applyAppearance()
                    if !model.firstRunDemo {
                        if let page = LaunchOptions.value("--page") {
                            await model.checkGameFolder()
                            if !model.needsGameFolder {
                                if page == "saves" { model.openSaves() }
                                else { model.settingsPage = SettingsPage(rawValue: page) }
                            }
                        }
                        await model.refreshBuilds()
                        await model.autoplay()
                    }
                }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1280, height: 800)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") { model.settingsPage = .general }
                    .keyboardShortcut(",")
                    .disabled(model.needsGameFolder)
                Button("Saves…") { model.openSaves() }
                    .disabled(model.needsGameFolder)
            }
        }
    }
}

/// Test hooks: `--page <name>` opens a Settings page, `--theme <id>` and `--appearance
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

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // A bare SwiftPM executable starts as a background process: make it a regular app.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

struct RootView: View {
    @Environment(AppModel.self) private var model

    private struct ArtKey: Equatable {
        var gameFolder: String?
        var backgroundStyle: BackdropStyle
        var backgroundImage: String?
    }

    var body: some View {
        @Bindable var model = model
        HomeView()
            .environment(\.theme, model.theme)
            .tint(model.theme.accent)
            .sheet(item: $model.settingsPage) { _ in
                SettingsSheet().environment(model)
                    .environment(\.theme, model.theme)
                    .tint(model.theme.accent)
                    .accentColor(model.theme.accent)
            }
            .sheet(isPresented: $model.showingSaves) {
                SavesView()
                    .environment(model)
                    .tint(model.theme.accent)
            }
            .sheet(isPresented: $model.showingLongStart) {
                if let start = model.longStart {
                    LongStartView(start: start) { model.showingLongStart = false; model.launch() } cancel: { model.showingLongStart = false }
                        .environment(\.theme, model.theme)
                        .tint(model.theme.accent)
                }
            }
            .alert("Setup complete", isPresented: $model.demoSetupComplete) {
                Button("OK", role: .cancel) {}
            } message: {
                Text("The folder is selected and Play is ready. This demo leaves the game closed.")
            }
            .task(id: model.settings.data.gameFolder) {
                await model.checkGameFolder()
            }
            .task(id: ArtKey(
                gameFolder: model.settings.data.gameFolder,
                backgroundStyle: model.settings.data.backgroundStyle,
                backgroundImage: model.settings.data.backgroundImage
            )) {
                await model.loadArt()
            }
            .onChange(of: model.settings.data.selectedBuild) { model.loadSwitches() }
    }
}

/// Settings: every tester and developer control, one page at a time.
struct SettingsSheet: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let page = model.settingsPage ?? .general
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Settings")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(.primary)
                    .padding(.horizontal, 12)
                    .padding(.top, 18)
                    .padding(.bottom, 12)

                ForEach(SettingsPage.allCases) { item in
                    let selected = item == page
                    Button {
                        model.settingsPage = item
                    } label: {
                        HStack(spacing: 9) {
                            Image(systemName: item.symbol)
                                .font(.system(size: 13, weight: selected ? .semibold : .regular))
                                .foregroundStyle(selected ? (colorScheme == .dark ? theme.accentSoft : theme.accent) : .secondary)
                                .frame(width: 18)
                            Text(item.title)
                                .font(.system(size: 13, weight: selected ? .semibold : .regular))
                                .foregroundStyle(selected ? Color.primary : Color.primary.opacity(0.84))
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(
                            selected ? theme.accent.opacity(colorScheme == .dark ? 0.18 : 0.12) : .clear,
                            in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }

                Spacer()
                RunBadge().padding(.bottom, 12)
            }
            .padding(.horizontal, 10)
            .frame(width: 214)
            .background(sidebarBackground)

            Rectangle()
                .fill(colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.09))
                .frame(width: 1)

            VStack(spacing: 0) {
                HStack(alignment: .center) {
                    Text(page.title)
                        .font(.system(size: 17, weight: .semibold))
                    Spacer()
                    Button("Done") { model.settingsPage = nil }
                        .keyboardShortcut(.cancelAction)
                        .buttonStyle(.borderedProminent)
                }
                .padding(.horizontal, 22)
                .frame(height: 54)

                Hairline()

                Group {
                    switch page {
                    case .general: GeneralView()
                    case .builds: BuildsView()
                    case .switches: SwitchesView()
                    case .storage: StorageView()
                    case .runs: RunsView()
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(minWidth: 960, idealWidth: 1040, minHeight: 620, idealHeight: 700)
        .background(sheetBackground)
    }

    private var sheetBackground: Color {
        colorScheme == .dark ? theme.sheetDark : Color(nsColor: .windowBackgroundColor)
    }

    private var sidebarBackground: Color {
        colorScheme == .dark ? theme.sidebarDark : Color(nsColor: .underPageBackgroundColor)
    }
}

/// The Settings sidebar's footer: what is running now.
struct RunBadge: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let runner = model.runner
        if runner.isActive {
            HStack(spacing: 9) {
                Circle()
                    .fill(runner.state == .stopping ? Color(hex: 0xE89B42) : Color(hex: 0x45C47A))
                    .frame(width: 7, height: 7)
                VStack(alignment: .leading, spacing: 2) {
                    Text(runner.stageTitle)
                        .font(.system(size: 11.5, weight: .semibold))
                        .lineLimit(1)
                    Text(runner.fpsText ?? "No frames yet")
                        .font(.system(size: 11).monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(10)
            .background(badgeFill, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(badgeBorder, lineWidth: 1))
        } else if let job = model.builds.job {
            HStack(spacing: 9) {
                ProgressView().controlSize(.small)
                Text(job).font(.system(size: 11.5)).lineLimit(2)
                Spacer(minLength: 0)
            }
            .padding(10)
            .background(badgeFill, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(badgeBorder, lineWidth: 1))
        }
    }

    private var badgeFill: Color {
        colorScheme == .dark ? Color.white.opacity(0.05) : Color.black.opacity(0.04)
    }

    private var badgeBorder: Color {
        colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.07)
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

    var body: some View {
        let isDark = colorScheme == .dark
        let ink: Color = isDark ? Color.white.opacity(0.84) : Color.primary
        let fill: Color = isDark ? Color(hex: 0x0F1015) : Color(nsColor: .textBackgroundColor)
        let border: Color = isDark ? Color.white.opacity(0.08) : Color.black.opacity(0.10)
        let shape = RoundedRectangle(cornerRadius: 8, style: .continuous)

        ScrollViewReader { proxy in
            ScrollView([.vertical, .horizontal]) {
                LazyVStack(alignment: .leading, spacing: 1) {
                    ForEach(Array(lines.suffix(800).enumerated()), id: \.offset) { index, line in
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
            .frame(minHeight: minHeight)
            .background(fill, in: shape)
            .overlay(shape.strokeBorder(border, lineWidth: 1))
            .onChange(of: lines.count) {
                proxy.scrollTo(min(lines.count, 800) - 1, anchor: .bottom)
            }
        }
    }
}

extension Date {
    var shortText: String { formatted(date: .abbreviated, time: .shortened) }
}

/// A clean inset selectable list using the theme's accent rather than neon outlines.
struct ThemedList<Item: Identifiable, Row: View>: View where Item.ID: Hashable {
    @Environment(\.theme) private var theme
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
                            selected ? theme.accent.opacity(colorScheme == .dark ? 0.20 : 0.13) : .clear,
                            in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture { selection = item.id }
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
