import Foundation

/// Paths and environment shared by every command the launcher starts.
enum Shell {
    static var home: URL { FileManager.default.homeDirectoryForCurrentUser }

    /// The launcher's own folder: settings, presets, run history, worktrees, lifts, shots.
    static var supportDirectory: URL {
        let url = home.appendingPathComponent("Library/Application Support/BareMetalVI Launcher", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// The folder `tools/macos/run-native.sh --settings` and run-native.sh use for their own settings.
    static var runtimeSettingsDirectory: URL {
        home.appendingPathComponent("Library/Application Support/BareMetalVI", isDirectory: true)
    }

    /// Where the runtime puts derived data and saves when no folder is chosen (baremetal-core config).
    static var defaultCacheDirectory: URL { home.appendingPathComponent(".cache/baremetal/cache", isDirectory: true) }
    static var defaultDataDirectory: URL { home.appendingPathComponent(".cache/baremetal/data", isDirectory: true) }

    /// A GUI app starts with a short PATH: add rustup, Homebrew and the system folders.
    static func environment(extraPath: [String] = []) -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        // The launcher decides every switch itself; an inherited one would change runs silently.
        for key in env.keys where key.hasPrefix("BAREMETAL_") || key.hasPrefix("VICTORY_") {
            env.removeValue(forKey: key)
        }
        let path = extraPath + [
            home.appendingPathComponent(".cargo/bin").path,
            "/opt/homebrew/opt/rustup/bin",
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/usr/bin", "/bin", "/usr/sbin", "/sbin",
        ]
        env["PATH"] = path.joined(separator: ":")
        env["TERM"] = "dumb"
        return env
    }

    /// Runs a command to completion and returns its output (stdout and stderr together).
    @discardableResult
    static func run(_ executable: String, _ arguments: [String], in directory: URL? = nil,
                    environment: [String: String]? = nil) async -> (status: Int32, output: String) {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = arguments
                if let directory { process.currentDirectoryURL = directory }
                process.environment = environment ?? Shell.environment()
                let pipe = Pipe()
                process.standardOutput = pipe
                process.standardError = pipe
                process.standardInput = FileHandle.nullDevice
                do {
                    try process.run()
                } catch {
                    continuation.resume(returning: (-1, "\(error.localizedDescription)"))
                    return
                }
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                process.waitUntilExit()
                continuation.resume(returning: (process.terminationStatus, String(decoding: data, as: UTF8.self)))
            }
        }
    }

    static func git(_ arguments: [String], in directory: URL,
                    environment: [String: String]? = nil) async -> (status: Int32, output: String) {
        await run("/usr/bin/git", ["-C", directory.path] + arguments, environment: environment)
    }

    // Let Git retry a busy ref lock with backoff. Keep the timeout local to this fetch.
    static func fetchArguments(_ arguments: [String]) -> [String] {
        ["-c", "core.filesRefLockTimeout=5000", "fetch"] + arguments
    }

    static func fetchEnvironment() -> [String: String] {
        var env = environment()
        env["LC_ALL"] = "C"
        return env
    }

    static let fetchLockMessage = "Git is busy updating this repository. Wait for the other Git operation to finish, then try again."

    static func fetchHitRefLock(_ output: String) -> Bool {
        output.split(separator: "\n").contains { line in
            line.contains("cannot lock ref ") && line.contains(".lock") && line.contains("File exists")
        }
    }

    /// The pinned toolchain's own `bin` (rust-toolchain.toml), first on PATH as AGENTS.md asks.
    static func toolchainBin(for worktree: URL) async -> String? {
        let file = worktree.appendingPathComponent("rust-toolchain.toml")
        guard let text = try? String(contentsOf: file, encoding: .utf8),
              let line = text.split(separator: "\n").first(where: { $0.trimmingCharacters(in: .whitespaces).hasPrefix("channel") }),
              let quote = line.firstIndex(of: "\""), let end = line[line.index(after: quote)...].firstIndex(of: "\"")
        else { return nil }
        let channel = String(line[line.index(after: quote)..<end])
        let result = await run("/bin/bash", ["-c", "rustup run \"$1\" rustc --print sysroot", "bash", channel], in: worktree)
        let sysroot = result.output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard result.status == 0, sysroot.hasPrefix("/") else { return nil }
        return sysroot + "/bin"
    }

    /// `du -sk` of a folder, in bytes; nil when it does not exist.
    static func size(of url: URL) async -> Int64? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let result = await run("/usr/bin/du", ["-sk", url.path])
        guard let kib = Int64(result.output.split(whereSeparator: { $0 == "\t" || $0 == " " }).first ?? "") else { return nil }
        return kib * 1024
    }

    static func stripEscapes(_ line: String) -> String {
        guard line.contains("\u{1b}") else { return line }
        return line.replacingOccurrences(of: "\u{1b}\\[[0-9;]*m", with: "", options: .regularExpression)
    }
}

/// A long-running command whose output arrives line by line on the main actor.
final class StreamingProcess {
    private let process = Process()
    private var buffer = Data()
    var pid: Int32 { process.processIdentifier }
    var isRunning: Bool { process.isRunning }

    init(executable: String, arguments: [String], directory: URL?, environment: [String: String]) {
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        if let directory { process.currentDirectoryURL = directory }
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
    }

    func start(onLine: @escaping @MainActor (String) -> Void, onExit: @escaping @MainActor (Int32) -> Void) throws {
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard let self else { return }
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            for line in self.lines(from: data) {
                Task { @MainActor in onLine(line) }
            }
        }
        process.terminationHandler = { process in
            let status = process.terminationStatus
            // Let the last output lines arrive before the exit is reported.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
                Task { @MainActor in onExit(status) }
            }
        }
        try process.run()
    }

    /// Sends one signal; never a second one, never SIGKILL (the game drains its GPU work on SIGTERM).
    func signal(_ value: Int32) {
        guard process.isRunning else { return }
        kill(process.processIdentifier, value)
    }

    private func lines(from data: Data) -> [String] {
        buffer.append(data)
        var lines: [String] = []
        while let newline = buffer.firstIndex(of: 0x0A) {
            let lineData = buffer[buffer.startIndex..<newline]
            lines.append(Shell.stripEscapes(String(decoding: lineData, as: UTF8.self)))
            buffer.removeSubrange(buffer.startIndex...newline)
        }
        return lines
    }
}

extension Int64 {
    var byteText: String { ByteCountFormatter.string(fromByteCount: self, countStyle: .file) }
}

/// Spawns and inspects detached background processes that survive the launcher closing.
enum DetachedProcess {
    /// Spawns `executable` in its own session (`POSIX_SPAWN_SETSID`, so `pgid == pid`) with
    /// stdin/stdout/stderr redirected to `/dev/null` and all other file descriptors closed.
    static func spawn(executable: String, arguments: [String], environment: [String: String]) throws -> pid_t {
        var fileActions: posix_spawn_file_actions_t?
        var rc = posix_spawn_file_actions_init(&fileActions)
        guard rc == 0 else { throw POSIXError(POSIXErrorCode(rawValue: rc) ?? .EIO) }
        defer { posix_spawn_file_actions_destroy(&fileActions) }

        for (fd, mode) in [(STDIN_FILENO, O_RDONLY), (STDOUT_FILENO, O_WRONLY), (STDERR_FILENO, O_WRONLY)] {
            rc = posix_spawn_file_actions_addopen(&fileActions, fd, "/dev/null", mode, 0)
            guard rc == 0 else { throw POSIXError(POSIXErrorCode(rawValue: rc) ?? .EIO) }
        }

        var attr: posix_spawnattr_t?
        rc = posix_spawnattr_init(&attr)
        guard rc == 0 else { throw POSIXError(POSIXErrorCode(rawValue: rc) ?? .EIO) }
        defer { posix_spawnattr_destroy(&attr) }

        let flags = Int16(POSIX_SPAWN_SETSID | POSIX_SPAWN_CLOEXEC_DEFAULT)
        rc = posix_spawnattr_setflags(&attr, flags)
        guard rc == 0 else { throw POSIXError(POSIXErrorCode(rawValue: rc) ?? .EIO) }

        let argvStrings = [executable] + arguments
        var cArgs: [UnsafeMutablePointer<CChar>?] = argvStrings.map { strdup($0) } + [nil]
        defer { for ptr in cArgs { free(ptr) } }

        let envStrings = environment.map { "\($0.key)=\($0.value)" }
        var cEnv: [UnsafeMutablePointer<CChar>?] = envStrings.map { strdup($0) } + [nil]
        defer { for ptr in cEnv { free(ptr) } }

        var pid: pid_t = 0
        rc = posix_spawn(&pid, executable, &fileActions, &attr, &cArgs, &cEnv)
        guard rc == 0 else { throw POSIXError(POSIXErrorCode(rawValue: rc) ?? .EIO) }
        return pid
    }

    /// Reaps a child spawned by this process so it never stays a zombie while the launcher stays open.
    static func reap(_ pid: pid_t, onExit: @escaping @Sendable (Int32) -> Void) {
        DispatchQueue.global(qos: .utility).async {
            var status: Int32 = 0
            while waitpid(pid, &status, 0) == -1 && errno == EINTR {}
            onExit(status)
        }
    }

    /// True while another process holds an exclusive `flock(2)` (e.g. via `lockf(1)`) on `url`.
    static func isLockHeld(at url: URL) -> Bool {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        if flock(fd, LOCK_EX | LOCK_NB) != 0 {
            return errno == EWOULDBLOCK
        }
        return false
    }
}
