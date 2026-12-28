import AppKit
import Foundation

/// The way from the first start to the game: what is missing, and the one thing to do next.
extension AppModel {
    // MARK: Setup

    var showsSetup: Bool {
        if firstRunDemo { return needsGameFolder }
        switch settings.data.setupFinished {
        case false: return true
        case true: return false
        // Players of an earlier launcher have both already.
        default: return settings.data.gameFolder == nil || (knowsBuilds && builds.builtBuilds.isEmpty)
        }
    }

    var setupStep: SetupStep {
        SetupStep.current(welcomed: firstRunDemo || settings.data.setupFinished != nil,
                          hasGame: settings.data.gameFolder != nil && gameFolderReady != false,
                          report: setup.report, checkSeen: setup.checkSeen)
    }

    var setupButton: SetupButton {
        SetupButton.of(setupStep, report: setup.report, checking: setup.checking || setup.settling || isCheckingSelection,
                       running: setup.running != nil, failed: setup.failure != nil, help: setup.help,
                       canCheck: setup.service != nil)
    }

    func beginSetup() {
        settings.data.setupFinished = false
        setup.checkSeen = false
        setup.report = nil
        Task { await checkSetup() }
    }

    func finishSetup() {
        settings.data.setupFinished = true
        area = .play
    }

    func leaveSetup() {
        setup.pause()
        settings.data.setupFinished = true
    }

    /// The picture the preparation is for, and folders that are not the usual ones.
    var setupEnvironment: [String: String] {
        let plan = launchPlan, rays = plan.arguments.contains("--hardware-rays")
        var environment = ["BAREMETAL_OUTPUT": rays ? "1920x1080" : "1280x720", "BAREMETAL_RENDER_SCALE": "0.6667"]
        for name in ["BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE", "BAREMETAL_UPSCALER", "BAREMETAL_MSC_DYLIB"] {
            if let value = plan.switches[name] { environment[name] = value }
        }
        if rays { environment["BAREMETAL_HARDWARE_RAYS_WANTED"] = "1" }
        if settings.data.protectGameFolder { environment["BAREMETAL_PROTECT_GAME_DIR_WANTED"] = "1" }
        environment["BAREMETAL_DATA_DIR"] = settings.data.dataDirectory
        return environment
    }

    func checkSetup() async {
        guard !firstRunDemo, settings.data.gameFolder != nil else { return }
        await setup.check(game: settings.gameFolder, environment: setupEnvironment)
        // The program also finds the game a folder above or below the chosen one.
        if let found = setup.report?.items.first(where: { $0.id == "game" && $0.state == .ok })?.value, !found.isEmpty, found != settings.data.gameFolder {
            settings.data.gameFolder = found
            await checkGameFolder()
        }
    }

    /// The button of the setup screen.
    func act(_ act: SetupButton.Act) {
        switch act {
        case .wait: break
        case .begin:
            settings.data.setupFinished = false
            Task { await checkSetup() }
        case .chooseGame:
            setup.failure = nil
            chooseGameFolder()
        case .checkAgain:
            setup.failure = nil
            Task { await checkSetup() }
        case .goOn: setup.checkSeen = true
        case .pause: setup.pause()
        case .play:
            finishSetup()
            play()
        case .close: NSApp.terminate(nil)
        case .fix(let item):
            switch item.action {
            case .none: break
            case .chooseGame:
                setup.failure = nil
                chooseGameFolder()
            // Another picture size takes a minute: nothing to warn of.
            case .prepare: if item.value == "size" { Task { await prepare() } } else { askToPrepare() }
            default: Task { await mend(item.action) }
            }
        }
    }

    private func mend(_ action: SetupItem.Action) async {
        defer { setup.settling = false }
        let ok = await setup.run(action, game: settings.gameFolder, environment: setupEnvironment)
        setup.settling = true
        if action == .installVersion {
            await refreshBuilds()
            if ok, let build = build(for: .main) { settings.data.selectedBuild = build.id }
        }
        // The next thing is known from a new look, also after a failure. What failed stays on the screen.
        await checkSetup()
    }

    /// Preparing takes long: battery and free space are spoken of first.
    func askToPrepare() {
        Task {
            if title == nil { await checkGameFolder() }
            warnings = PreparationWarnings.now(small: longStart?.small == true) + [title?.warning].compactMap { $0 }
            if warnings.isEmpty { await prepare() }
        }
    }

    func prepare() async {
        warnings = []
        guard setup.service != nil, showsSetup || setupPrepares else { play(); return }
        runner.failure = nil
        let ok = await setup.run(.prepare, game: settings.gameFolder, environment: setupEnvironment)
        if ok { Notifier.tell("The game is prepared", "Open the launcher and press Play.") }
        else if setup.failure != nil { Notifier.tell("Preparing has stopped", "Open the launcher to go on.") }
        if showsSetup { await checkSetup() }
    }

    /// The setup program prepares its own version, and only one whose script can do that alone. For every other
    /// version the start itself prepares the game.
    private var setupPrepares: Bool {
        guard let build = selectedBuild else { return false }
        let own = Shell.supportDirectory.appendingPathComponent("worktrees/branch-main").resolvingSymlinksInPath()
        guard build.path.resolvingSymlinksInPath() == own else { return false }
        return (try? String(contentsOf: build.path.appendingPathComponent("tools/macos/run-native.sh"), encoding: .utf8))?.contains("--lift-only") == true
    }

    // MARK: The game folder

    /// Looks in the usual places; the player asked for it.
    func searchGame() async {
        guard !searching else { return }
        searching = true
        selectionMessage = nil
        foundGames = await Task.detached { GameFinder.find(in: GameFinder.likelyPlaces) }.value
        searching = false
    }

    // MARK: The Play button

    var homeFacts: HomeState.Facts {
        let runner = runner
        let lastFailed: Bool = if case .finished(let code) = runner.state { !runner.endedWell(code) && !runner.stoppedByLauncher }
            else { settings.history.first.map { $0.ended != nil && !$0.endedWell && $0.stopped != true } ?? false }
        return HomeState.Facts(
            hasFolderPath: settings.data.gameFolder != nil, folderReady: gameFolderReady,
            hasVersion: selectedBuild != nil || firstRunDemo, versionRuns: selectedBuild?.isRunnable ?? true,
            lookingForVersions: builds.loading || !knowsBuilds, gettingVersion: builds.job != nil,
            gameActive: runner.isActive, gameClosing: runner.state == .stopping, gameHasWindow: runner.state == .running,
            preparing: setup.running != nil || (runner.state == .starting && runner.progress.stage == .translate && runner.progress.fraction != nil), needsPreparing: longStart.map { $0.translate && !$0.small } ?? false,
            updateReady: updateReady, lastRunFailed: lastFailed)
    }

    var homeState: HomeState { HomeState(homeFacts) }

    func act() {
        switch homeState.action {
        case .wait: break
        case .setUp: beginSetup()
        case .chooseGame: chooseGameFolder()
        case .showGame: runner.showGame()
        case .pause: stopWork()
        case .prepare: askToPrepare()
        case .update: getNewest(channel ?? .main)
        case .play: play()
        }
    }

    var isBusy: Bool { runner.isActive || builds.job != nil || setup.running != nil }

    /// Stops what is under way; it goes on from there the next time.
    func stopWork() {
        if runner.isActive { runner.stop() }
        if builds.job != nil { builds.cancel() }
        setup.pause()
    }

    /// Asks the project's page whether the chosen version has a newer one. Only for the launcher's own copy.
    func lookForUpdate() async {
        guard !firstRunDemo, let channel, let build = selectedBuild, build.managed else { updateReady = false; return }
        async let here = Shell.git(["rev-parse", "HEAD"], in: build.path)
        async let there = Shell.git(["ls-remote", "origin", "refs/heads/\(channel.rawValue)"], in: build.path, environment: Shell.fetchEnvironment())
        let (mine, newest) = await (here, there)
        guard mine.status == 0, newest.status == 0, let hash = newest.output.split(whereSeparator: \.isWhitespace).first, hash.count == 40,
              selectedBuild?.id == build.id else { return }
        updateReady = mine.output.trimmingCharacters(in: .whitespacesAndNewlines) != hash
    }

    func loadKeys() {
        keyMap = selectedBuild.flatMap {
            KeyMap.read(checkout: $0.path, controls: savesRoot.appendingPathComponent("controls.txt"), switches: settings.data.switchValues)
        }
    }

    // MARK: Saves

    private var savesRoot: URL {
        settings.selectedSaveProfile?.folder ?? settings.data.dataDirectory.map { URL(fileURLWithPath: $0) }
            ?? settings.data.switchValues["BAREMETAL_DATA_DIR"].map { URL(fileURLWithPath: $0) } ?? Shell.defaultDataDirectory
    }
    var backupFolder: URL { Shell.supportDirectory.appendingPathComponent("Backups", isDirectory: true) }

    func loadBackups() { backups = SaveBackups.list(in: backupFolder) }

    func backUpSaves() { changeSaves("Your saves are backed up.") { try SaveBackups.make(of: $0, game: $1, library: self.backupFolder) } }

    func restore(_ backup: SaveBackup) {
        changeSaves("Your saves are back as they were on \(backup.date.shortText). What was there before is in the list too.") {
            try SaveBackups.restore(backup, to: $0, game: $1, library: self.backupFolder)
        }
    }

    private func changeSaves(_ done: String, _ work: (URL, URL) throws -> Void) {
        guard !runner.isActive else { return }
        guard let game = settings.gameFolder, gameFolderReady == true else { backupMessage = "Choose your game folder first."; return }
        do {
            try work(savesRoot, game)
            backupMessage = done
        } catch { backupMessage = error.localizedDescription }
        loadBackups()
    }

    // MARK: Help

    func helpLog() async -> String {
        let run = settings.history.first
        let log = runner.logURL ?? run?.logPath.map { URL(fileURLWithPath: $0) }
        let game = settings.data.gameFolder
        let facts = ["macOS \(ProcessInfo.processInfo.operatingSystemVersionString)", mac.text,
                     "version: \(selectedBuild.map { "\($0.label), \($0.commit)" } ?? "none")",
                     "picture: \(preset.title) \(launchPlan.arguments.joined(separator: " ")) "
                        + launchPlan.switches.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " "),
                     "setup: " + (setup.report?.items.map { "\($0.id) \($0.state.rawValue)" }.joined(separator: ", ") ?? "not checked"),
                     setup.failure ?? "", run.map { "last game: \($0.started.shortText), code \($0.exitCode.map(String.init) ?? "?")" } ?? ""]
        let output = runner.output, install = builds.jobLog
        return await Task.detached {
            func lines(_ text: String) -> [String] { text.components(separatedBy: "\n") }
            // After a new start of the launcher the last output is only in its file.
            let start = output.isEmpty ? StartFailure.read(GameRunner.outputFile) : output
            let preparation = StartFailure.read(SetupModel.log(of: .prepare))
            let logLines = log.flatMap { try? Data(contentsOf: $0, options: .mappedIfSafe) }.map { lines(Shell.stripEscapes(String(decoding: $0, as: UTF8.self))) } ?? []
            return HelpLog.text([("This Mac", facts.filter { !$0.isEmpty }), ("Start of the game", start), ("Preparing the game", preparation), ("Putting the version in place", install), ("Log of the game", logLines)], game: game)
        }.value
    }
}
