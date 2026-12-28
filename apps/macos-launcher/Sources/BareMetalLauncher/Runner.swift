import AppKit
import Foundation
import Observation

struct FPSSample: Identifiable, Hashable {
    var id: Double { seconds }
    var seconds: Double
    var fps: Double
}

/// One game session: tools/macos/run-native.sh of the chosen checkout, its log, and its stop.
@MainActor @Observable
final class GameRunner {
    enum State: Equatable { case idle, starting, running, stopping, finished(Int32) }

    var state: State = .idle
    var logTail: [String] = []
    var output: [String] = []
    var progress = RunProgress()
    /// When the last 64 real pictures were done.
    var lastPictures: Date?
    var started: Date?
    var logURL: URL?
    var summary = ""
    var screenshots: [URL] = []
    var record: RunRecord?
    var reportMessage: String?
    /// Set when a run ended by itself before the title started.
    var failure: StartFailure?
    var previousSessionPID: Int32?
    /// Everything the script of the last run said; `output` holds only the end of a very long one.
    nonisolated static var outputFile: URL { StartFailure.logs.appendingPathComponent("start.log") }

    var isActive: Bool { state == .starting || state == .running || state == .stopping }
    /// Stop was pressed: run-native.sh then exits 130 after the game's clean stop, which is no failure.
    var stoppedByLauncher = false

    /// Whether a finished run ended as intended: on its own with 0, or by Stop with 130.
    func endedWell(_ code: Int32) -> Bool { code == 0 || (stoppedByLauncher && code == 130) }

    /// How the last game went, in words for a player; nil before one has ended.
    var story: String? {
        guard case .finished(let code) = state else { return nil }
        return RunProgress.story(RunProgress.inShort(summary), started: logURL != nil, well: endedWell(code) || stoppedByLauncher)
    }

    private var process: StreamingProcess?
    private var tailTimer: Timer?
    private var captureTimer: Timer?
    private var logHandle: FileHandle?
    private var outputHandle: FileHandle?
    private var game: String?
    private var partial = Data()
    private var ticks = 0
    private var environment: [String: String] = [:]
    private var checkout: URL?
    private var runSaveDirectory: URL?
    private let gameProcess: () -> Int32?

    init(gameProcess: @escaping () -> Int32? = GameRunner.currentGamePID) {
        self.gameProcess = gameProcess
    }

    struct Launch {
        var build: BuildInfo
        var gameFolder: URL
        var arguments: [String]
        var switches: [String: String]
        var presetName: String
        var protectGameFolder: Bool
        var captureEvery: Int?
        var dataDirectory: URL?
        var cacheDirectory: URL?
        var saveProfile: SaveProfile? = nil
    }

    func launch(_ launch: Launch, store: SettingsStore) {
        guard !isActive else { return }
        previousSessionPID = gameProcess()
        guard previousSessionPID == nil else { return }
        let shots = Shell.supportDirectory.appendingPathComponent("shots/\(Self.stamp())", isDirectory: true)
        try? FileManager.default.createDirectory(at: shots, withIntermediateDirectories: true)

        var env = Shell.environment()
        for (key, value) in launch.switches where !value.isEmpty {
            env[key] = value.replacingOccurrences(of: "{shots}", with: shots.path)
        }
        if let directory = launch.dataDirectory { env["BAREMETAL_DATA_DIR"] = directory.path }
        if let directory = launch.cacheDirectory { env["BAREMETAL_CACHE_DIR"] = directory.path }
        if let profile = launch.saveProfile {
            do {
                let usual = env["BAREMETAL_DATA_DIR"].map { URL(fileURLWithPath: $0, relativeTo: launch.build.path).absoluteURL }
                    ?? store.dataDirectory
                let run = try SaveDirectory.makeRunDirectory(saves: profile.folder, usual: usual, game: launch.gameFolder)
                runSaveDirectory = run
                env["BAREMETAL_DATA_DIR"] = run.path
            } catch {
                reset()
                output.append("Could not prepare \(profile.name): \(error.localizedDescription)")
                state = .finished(-1)
                return
            }
        }
        let (executable, arguments) = Self.command(launch, environment: &env)
        environment = env
        checkout = launch.build.path

        reset()
        openOutput(game: launch.gameFolder)
        state = .starting
        started = Date()
        record = RunRecord(buildName: launch.build.label, buildPath: launch.build.path.path, commit: launch.build.commit,
                           preset: launch.presetName, started: Date(), logPath: nil,
                           shotsPath: shots.path, switches: launch.switches, arguments: launch.arguments)
        let process = StreamingProcess(executable: executable, arguments: arguments, directory: launch.build.path, environment: env)
        self.process = process
        keep("$ " + ([executable] + arguments).joined(separator: " "))
        do {
            try process.start(onLine: { [weak self] line in self?.scriptLine(line) },
                              onExit: { [weak self] status in self?.finished(status, store: store) })
        } catch {
            keep("Could not start: \(error.localizedDescription)")
            failure = StartFailure(lines: output, file: Self.outputFile, game: game)
            state = .finished(-1)
            clearRunSaveDirectory()
            return
        }
        tailTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.tick() }
        }
        if let every = launch.captureEvery, every > 0 {
            captureTimer = Timer.scheduledTimer(withTimeInterval: TimeInterval(every), repeats: true) { [weak self] _ in
                Task { @MainActor in self?.captureWindow(into: shots) }
            }
        }
    }

    /// What starts the script. A script that knows BAREMETAL_PROTECT_GAME_DIR guards the game folder by itself, and its
    /// program refuses to start inside another sandbox; an older one is wrapped in sandbox-exec. Never both.
    nonisolated static func command(_ launch: Launch, environment: inout [String: String]) -> (executable: String, arguments: [String]) {
        // No --lifted: the script finds or makes the translation for these settings itself.
        let script = "tools/macos/run-native.sh"
        let arguments = [script] + launch.arguments + [launch.gameFolder.path]
        // Also when it came from the player's own switches.
        environment.removeValue(forKey: "BAREMETAL_PROTECT_GAME_DIR")
        guard launch.protectGameFolder else { return ("/bin/bash", arguments) }
        let text = (try? String(contentsOf: launch.build.path.appendingPathComponent(script), encoding: .utf8)) ?? ""
        if text.contains("BAREMETAL_PROTECT_GAME_DIR") {
            environment["BAREMETAL_PROTECT_GAME_DIR"] = launch.gameFolder.path
            return ("/bin/bash", arguments)
        }
        // No process of the run may write into the game folder. exec keeps one process, so the stop signal still
        // reaches run-native.sh.
        let quoted = launch.gameFolder.path.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        return ("/usr/bin/sandbox-exec",
                ["-p", "(version 1) (allow default) (deny file-write* (subpath \"\(quoted)\"))", "/bin/bash"] + arguments)
    }

    /// The clean stop: SIGTERM to run-native.sh, whose trap passes it to the game; the game wakes
    /// and drains its GPU work (freeing the GPU memory it holds) and exits. Sent once only.
    func stop() {
        guard state == .running || state == .starting else { return }
        state = .stopping
        stoppedByLauncher = true
        // Before the title starts the script has no trap: its compilers would go on alone.
        if logURL == nil, let process { Self.children(of: process.pid).forEach { kill($0, SIGTERM) } }
        process?.signal(SIGTERM)
    }

    /// Brings the game's own window to the front.
    func showGame() {
        guard let process else { return }
        Self.children(of: process.pid).lazy.compactMap { NSRunningApplication(processIdentifier: $0) }
            .first { $0.activationPolicy == .regular }?.activate()
    }

    /// The processes below one of ours, from `ps`.
    private static func children(of root: Int32) -> [Int32] {
        descendants(of: root, in: processList("pid=,ppid="))
    }

    private nonisolated static func processList(_ fields: String) -> String {
        let ps = Process()
        let pipe = Pipe()
        ps.executableURL = URL(fileURLWithPath: "/bin/ps")
        ps.arguments = ["-axo", fields]
        ps.standardOutput = pipe
        guard (try? ps.run()) != nil else { return "" }
        return String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    }

    nonisolated static func currentGamePID() -> Int32? {
        gamePID(in: processList("pid=,ppid=,comm="), launcher: getpid())
    }

    /// A child of the launcher itself is its shader cache warm-up, which runs the same program: a game runs below a script.
    nonisolated static func gamePID(in processList: String, launcher: Int32) -> Int32? {
        for line in processList.split(separator: "\n") {
            let fields = line.split(maxSplits: 2, whereSeparator: \.isWhitespace)
            guard fields.count == 3, let pid = Int32(fields[0]), Int32(fields[1]) != launcher else { continue }
            let name = fields[2].trimmingCharacters(in: .whitespaces).lowercased()
            // macOS may print only the parenthesized name while the process exits.
            if name == "baremetal" || name == "(baremetal)" || name.hasSuffix("/baremetal") { return pid }
        }
        return nil
    }

    nonisolated static func descendants(of root: Int32, in ps: String) -> [Int32] {
        let pairs = ps.split(separator: "\n").map { $0.split(separator: " ").compactMap { Int32($0) } }.filter { $0.count == 2 }
        var found = [root], next = 0
        while next < found.count {
            found += pairs.filter { $0[1] == found[next] && !found.contains($0[0]) }.map { $0[0] }
            next += 1
        }
        return Array(found.dropFirst())
    }

    private func reset() {
        stoppedByLauncher = false
        logTail = []; output = []; progress = RunProgress(); lastPictures = nil; ticks = 0
        summary = ""; screenshots = []; logURL = nil; logHandle = nil; partial = Data()
        reportMessage = nil; failure = nil; outputHandle = nil
    }

    /// The game cannot be read: said in place of a start that would only fail later.
    func refuse(_ problem: String, game: URL) {
        guard !isActive else { return }
        reset()
        openOutput(game: game)
        keep(problem)
        failure = StartFailure(lines: output, file: Self.outputFile, game: self.game)
        outputHandle = nil
        state = .finished(-1)
    }

    private func openOutput(game: URL) {
        self.game = game.path
        try? FileManager.default.createDirectory(at: StartFailure.logs, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: Self.outputFile.path, contents: nil)
        outputHandle = try? FileHandle(forWritingTo: Self.outputFile)
    }

    private func keep(_ line: String) {
        output.append(line)
        if output.count > 20_000 { output.removeFirst(5_000) }
        try? outputHandle?.write(contentsOf: Data((line + "\n").utf8))
    }

    private func scriptLine(_ line: String) {
        keep(line)
        if line.hasPrefix("Log: "), let checkout {
            let path = String(line.dropFirst(5))
            logURL = path.hasPrefix("/") ? URL(fileURLWithPath: path) : checkout.appendingPathComponent(path)
            record?.logPath = logURL?.path
            if state == .starting { state = .running }
            if progress.fraction != nil { Notifier.tell("The game is prepared", "It starts now. The window stays dark for a while the first time.") }
        }
        progress.scriptLine(line)
    }

    /// What the run does now, or how it ended.
    var stageTitle: String {
        switch state {
        case .idle: ""
        case .starting, .running: progress.stage.title
        case .stopping: "The game is closing"
        case .finished(let code): endedWell(code) ? (stoppedByLauncher ? "Stopped" : "Ended") : "Ended with a fault (code \(code))"
        }
    }

    /// Real and shown pictures a second, always as two numbers.
    var fpsText: String? {
        guard let real = progress.realFPS, let shown = progress.shownFPS else { return nil }
        return String(format: "%.1f real fps, %.1f shown", real, shown)
    }

    private func tick() {
        readLog()
        ticks += 1
        // Every 10 s: the parts of the translation that are done. A build whose script does not say how many it
        // compiles tells it only for a first one.
        if ticks % 20 == 0, progress.stage == .translate, let folder = progress.translation, !progress.translationLength.isEmpty {
            let compiling = progress.compiling
            Task {
                let parts = await Task.detached { RunProgress.translated(in: folder, since: compiling?.since) }.value
                let all = compiling?.parts ?? parts.all
                guard progress.stage == .translate, all > 0 else { return }
                progress.fraction = Double(min(parts.done, all)) / Double(all)
                progress.detail = "\(min(parts.done, all)) of \(all) parts done. \(progress.translationLength)"
            }
        }
    }

    private func readLog() {
        guard let logURL else { return }
        if logHandle == nil { logHandle = try? FileHandle(forReadingFrom: logURL) }
        guard let handle = logHandle else { return }
        let data = handle.readDataToEndOfFile()
        guard !data.isEmpty else { return }
        partial.append(data)
        while let newline = partial.firstIndex(of: 0x0A) {
            let line = Shell.stripEscapes(String(decoding: partial[partial.startIndex..<newline], as: UTF8.self))
            partial.removeSubrange(partial.startIndex...newline)
            logLine(line)
        }
        if logTail.count > 600 { logTail.removeFirst(logTail.count - 500) }
    }

    private func logLine(_ line: String) {
        // The names of damaged files are for the player: all of them.
        logTail.append(line.count > 400 && StartFailure.damagedFiles([line]) == nil ? String(line.prefix(400)) + "…" : line)
        progress.logLine(line)
        if line.contains("native draws so far") { lastPictures = Date() }
    }

    private func finished(_ status: Int32, store: SettingsStore) {
        readLog()
        clearRunSaveDirectory()
        tailTimer?.invalidate(); tailTimer = nil
        captureTimer?.invalidate(); captureTimer = nil
        // Stopped before the script had its trap: the same as its 130 later on.
        let status = stoppedByLauncher && logURL == nil ? 130 : status
        if logURL == nil, !endedWell(status) {
            StartFailure.translatorLog(output).forEach(keep)
            failure = StartFailure(lines: output, file: Self.outputFile, game: game)
        } else if let logURL, !endedWell(status), let line = StartFailure.damagedFiles(logTail) {
            failure = StartFailure(cause: line.prefix(1).uppercased() + line.dropFirst(), reason: [line], file: logURL)
        }
        outputHandle = nil
        state = .finished(status)
        record?.ended = Date()
        record?.exitCode = status
        record?.stopped = stoppedByLauncher
        record?.reachedWorld = progress.stage == .world
        if let record { store.history.insert(record, at: 0) }
        Task {
            await loadSummary()
            screenshots = Self.images(in: [record?.shotsPath, logURL?.deletingLastPathComponent().path].compactMap { $0 })
        }
    }

    private func clearRunSaveDirectory() {
        if let runSaveDirectory { try? FileManager.default.removeItem(at: runSaveDirectory) }
        runSaveDirectory = nil
    }

    func loadSummary() async {
        guard let logURL, let checkout else { return }
        let result = await Shell.run("/bin/bash", ["tools/macos/run-summary.sh", logURL.path], in: checkout)
        summary = result.output
    }

    /// Images the run wrote (dump switches) or the launcher took, newest last, at most 12.
    static func images(in folders: [String]) -> [URL] {
        let extensions = ["png", "ppm", "jpg", "jpeg"]
        var found: [(URL, Date)] = []
        for folder in folders {
            guard let enumerator = FileManager.default.enumerator(at: URL(fileURLWithPath: folder),
                                                                  includingPropertiesForKeys: [.contentModificationDateKey]) else { continue }
            for case let url as URL in enumerator where extensions.contains(url.pathExtension.lowercased()) {
                let date = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
                found.append((url, date))
            }
        }
        return found.sorted { $0.1 < $1.1 }.suffix(12).map(\.0)
    }

    /// Screenshot of the game window (the window of a child of run-native.sh) with screencapture.
    private func captureWindow(into folder: URL) {
        guard state == .running, let pid = process?.pid else { return }
        Task {
            let children = await Shell.run("/usr/bin/pgrep", ["-P", "\(pid)"]).output
                .split(separator: "\n").compactMap { Int32($0) }
            guard let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]],
                  let window = windows.first(where: { children.contains(($0[kCGWindowOwnerPID as String] as? Int32) ?? -1)
                      && (($0[kCGWindowLayer as String] as? Int) ?? 1) == 0 }),
                  let number = window[kCGWindowNumber as String] as? Int else { return }
            let file = folder.appendingPathComponent("window-\(Self.stamp()).png")
            await Shell.run("/usr/sbin/screencapture", ["-x", "-o", "-l\(number)", file.path])
        }
    }

    /// tools/macos/tester-report.sh on the run's log: copies the issue body and reveals the .gz.
    func copyTesterReport(log: URL, checkout: URL, switches: [String: String]) async {
        reportMessage = "Making the report…"
        var env = Shell.environment()
        for (key, value) in switches where !value.isEmpty { env[key] = value }
        let result = await Shell.run("/bin/bash", ["tools/macos/tester-report.sh", log.path], in: checkout, environment: env)
        guard result.status == 0, let marker = result.output.range(of: "----- issue body -----\n") else {
            reportMessage = "tester-report.sh failed: " + result.output.suffix(300)
            return
        }
        let body = String(result.output[marker.upperBound...])
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(body, forType: .string)
        if let line = result.output.split(separator: "\n").first(where: { $0.hasPrefix("Scrubbed log: ") }) {
            let gz = URL(fileURLWithPath: String(line.dropFirst("Scrubbed log: ".count)))
            NSWorkspace.shared.activateFileViewerSelecting([gz])
            reportMessage = "Issue body copied. Attach \(gz.lastPathComponent) (shown in Finder) to the Tester report issue."
        } else {
            reportMessage = "Issue body copied."
        }
    }

    static func stamp() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: Date())
    }
}
