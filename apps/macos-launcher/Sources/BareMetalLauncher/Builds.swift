import Foundation
import Observation

/// A checkout of the repository (the clone itself or one of its worktrees) and what is built in it.
struct BuildInfo: Identifiable, Hashable {
    var id: String { path.path }
    var path: URL
    var branch: String?
    var commit: String
    var subject: String
    var commitDate: Date?
    /// Modification time of target/release/baremetal (the native arm64 host).
    var arm64Built: Date?
    /// run-native.sh of this checkout takes --lifted and it has tools/macos/lift-all.sh.
    /// Older checkouts ran only under Rosetta, which the launcher no longer runs.
    var sourceSupportsArm64: Bool
    var managed: Bool
    /// This checkout's lift-all.sh has the store mode (#816): lifts keyed by their inputs, shared by checkouts.
    var liftStoreSupported = false

    var name: String { path.lastPathComponent }
    var label: String { branch.map { "\(name) (\($0))" } ?? name }
    var isBuilt: Bool { arm64Built != nil }
    var lastBuilt: Date? { arm64Built }

    var binary: URL { path.appendingPathComponent("target/release/baremetal") }

    /// The checkout has the arm64 path and its host is built.
    var isRunnable: Bool { arm64Built != nil && sourceSupportsArm64 }

    /// The lift folder the launcher keeps for this checkout (game-derived: outside every repository).
    /// With the store mode it is a link to a lift in `liftStore` that checkouts with the same inputs share.
    var liftDirectory: URL {
        let key = path.path.replacingOccurrences(of: "/", with: "_")
        return Shell.supportDirectory.appendingPathComponent("lift/\(key)", isDirectory: true)
    }

    /// Lifts keyed by their inputs (lift-all.sh --store, #816); the checkout keys above start with "_".
    static var liftStore: URL { Shell.supportDirectory.appendingPathComponent("lift/store", isDirectory: true) }

    /// The lift-all.sh command line, run in the checkout: the shared store when its script has one,
    /// otherwise the checkout's own lift folder as before.
    static func liftArguments(game: URL, lift: URL, store: URL, storeSupported: Bool, jobs: Int) -> [String] {
        storeSupported
            ? ["tools/macos/lift-all.sh", game.path, "--store", store.path, "--link", lift.path, "\(jobs)"]
            : ["tools/macos/lift-all.sh", game.path, lift.path, "\(jobs)"]
    }

    var liftReady: Bool {
        FileManager.default.fileExists(atPath: liftDirectory.appendingPathComponent(".inputs").path)
    }
}

struct RemoteBranch: Identifiable, Hashable {
    var id: String { name }
    var name: String
    var date: String
    var subject: String
}

struct PullRequest: Identifiable, Hashable, Decodable {
    struct Author: Hashable, Decodable { var login: String }
    var number: Int
    var title: String
    var headRefName: String
    var author: Author
    var isDraft: Bool
    var updatedAt: String
    var id: Int { number }
}

enum BuildSource: Hashable {
    case branch(String)
    case pullRequest(Int)
    case worktree(URL)

    var slug: String {
        switch self {
        case .branch(let name): "branch-" + name.replacingOccurrences(of: "[^A-Za-z0-9._-]", with: "-", options: .regularExpression)
        case .pullRequest(let number): "pr-\(number)"
        case .worktree(let url): url.lastPathComponent
        }
    }

    var title: String {
        switch self {
        case .branch(let name): "branch \(name)"
        case .pullRequest(let number): "pull request #\(number)"
        case .worktree(let url): url.lastPathComponent
        }
    }
}

/// Metadata for the running (or most recently started) detached build job, written once before spawn.
struct ActiveBuildMetadata: Codable, Equatable {
    var id: String
    var title: String
    var repository: String
    var worktreeRoot: String
    var startedAt: Date
}

/// Live status updated atomically by the detached build worker in `status.txt`.
struct ActiveBuildStatus: Equatable {
    enum State: String {
        case starting, running, succeeded, failed, cancelled
    }

    var state: State = .starting
    var pid: Int32 = 0
    var pgid: Int32 = 0
    var expectedCrates = 0
    var compileOffset: Int64 = -1
    var step = ""

    static func parse(_ text: String) -> ActiveBuildStatus {
        var status = ActiveBuildStatus()
        for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
            guard let eq = line.firstIndex(of: "=") else { continue }
            let key = String(line[..<eq])
            let value = String(line[line.index(after: eq)...])
            switch key {
            case "state": status.state = State(rawValue: value) ?? status.state
            case "pid": status.pid = Int32(value) ?? 0
            case "pgid": status.pgid = Int32(value) ?? 0
            case "expected_crates": status.expectedCrates = Int(value) ?? 0
            case "compile_offset": status.compileOffset = Int64(value) ?? -1
            case "step": status.step = value
            default: break
            }
        }
        return status
    }
}

@MainActor @Observable
final class BuildStore {
    var builds: [BuildInfo] = []
    var branches: [RemoteBranch] = []
    var pullRequests: [PullRequest] = []
    private var pendingLoads = 0
    var loading: Bool { pendingLoads > 0 }
    var message: String?

    // The running (or most recently observed) build job.
    var job: String?
    var jobStep = ""
    var jobStarted: Date?
    var jobLog: [String] = []
    var compiled = 0
    var expectedCrates = 0
    var jobFailed = false

    /// Folder for persistent detached-build state (lock, metadata, status, log, worker script).
    /// Tests redirect this to a temporary directory.
    var stateDirectory: URL = Shell.supportDirectory.appendingPathComponent("build", isDirectory: true)
    /// Root folder for lifts (matches BuildInfo.liftDirectory / BuildInfo.liftStore). Tests redirect this.
    var liftRoot: URL = Shell.supportDirectory.appendingPathComponent("lift", isDirectory: true)
    /// Prepended to PATH for build jobs (empty in production; used by tests).
    var extraPath: [String] = []

    @ObservationIgnored private var activePGID: Int32?
    @ObservationIgnored private var ownedPID: Int32?
    @ObservationIgnored private var ownedProcessExited = false
    @ObservationIgnored private var cancelled = false
    @ObservationIgnored private var logOffset: UInt64 = 0
    @ObservationIgnored private var logPartial = Data()
    @ObservationIgnored private var compileOffset: Int64 = -1
    @ObservationIgnored private var onJobFinished: (@MainActor () async -> Void)?
    @ObservationIgnored private nonisolated(unsafe) var pollTask: Task<Void, Never>?

    deinit {
        pollTask?.cancel()
    }

    var lockFile: URL { stateDirectory.appendingPathComponent("build.lock") }
    var metadataFile: URL { stateDirectory.appendingPathComponent("meta.json") }
    var statusFile: URL { stateDirectory.appendingPathComponent("status.txt") }
    var logFile: URL { stateDirectory.appendingPathComponent("build.log") }
    private var workerFile: URL { stateDirectory.appendingPathComponent("worker.sh") }

    var builtBuilds: [BuildInfo] { builds.filter(\.isBuilt).sorted { ($0.lastBuilt ?? .distantPast) > ($1.lastBuilt ?? .distantPast) } }

    func refresh(repository: URL, worktreeRoot: URL) async {
        pendingLoads += 1
        defer { pendingLoads -= 1 }
        let list = await Shell.git(["worktree", "list", "--porcelain"], in: repository)
        guard list.status == 0 else {
            builds = []
            message = "Not a git repository: \(repository.path)"
            return
        }
        message = nil
        var found: [(URL, String?)] = []
        var current: URL?
        var branch: String?
        for line in list.output.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.hasPrefix("worktree ") {
                if let current { found.append((current, branch)) }
                current = URL(fileURLWithPath: String(line.dropFirst(9)))
                branch = nil
            } else if line.hasPrefix("branch ") {
                branch = String(line.dropFirst(7)).replacingOccurrences(of: "refs/heads/", with: "")
            }
        }
        if let current { found.append((current, branch)) }
        let root = worktreeRoot.standardizedFileURL.path
        var result: [BuildInfo] = []
        await withTaskGroup(of: BuildInfo?.self) { group in
            for (url, branch) in found {
                group.addTask { await Self.inspect(url, branch: branch, managed: url.standardizedFileURL.path.hasPrefix(root + "/")) }
            }
            for await info in group { if let info { result.append(info) } }
        }
        builds = result.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    nonisolated static func inspect(_ url: URL, branch: String?, managed: Bool) async -> BuildInfo? {
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("Cargo.toml").path) else { return nil }
        let log = await Shell.git(["log", "-1", "--format=%h%x09%cI%x09%s"], in: url)
        let parts = log.output.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: "\t", maxSplits: 2).map(String.init)
        let mtime: (String) -> Date? = { relative in
            (try? FileManager.default.attributesOfItem(atPath: url.appendingPathComponent(relative).path))?[.modificationDate] as? Date
        }
        let runNative = (try? String(contentsOf: url.appendingPathComponent("tools/macos/run-native.sh"), encoding: .utf8)) ?? ""
        let liftAll = (try? String(contentsOf: url.appendingPathComponent("tools/macos/lift-all.sh"), encoding: .utf8)) ?? ""
        let arm64Source = runNative.contains("--lifted") && !liftAll.isEmpty
        return BuildInfo(
            path: url, branch: branch,
            commit: parts.first ?? "?",
            subject: parts.count > 2 ? parts[2] : "",
            commitDate: parts.count > 1 ? ISO8601DateFormatter().date(from: parts[1]) : nil,
            arm64Built: mtime("target/release/baremetal"),
            sourceSupportsArm64: arm64Source, managed: managed,
            liftStoreSupported: liftAll.contains("--store <root> --link <path>"))
    }

    func loadBranches(repository: URL) async {
        pendingLoads += 1
        defer { pendingLoads -= 1 }
        let fetch = await Shell.git(Shell.fetchArguments(["--prune", "origin"]),
                                    in: repository, environment: Shell.fetchEnvironment())
        if fetch.status == 0 {
            message = nil
        } else if Shell.fetchHitRefLock(fetch.output) {
            message = Shell.fetchLockMessage
        } else {
            // Only the error lines: a prune lists every deleted branch before them.
            let errors = fetch.output.split(separator: "\n").filter { $0.hasPrefix("error") || $0.hasPrefix("fatal") }
            message = "git fetch: " + (errors.last.map(String.init) ?? "failed (exit \(fetch.status))")
        }
        let refs = await Shell.git(["for-each-ref", "--sort=-committerdate",
                                    "--format=%(refname:short)%09%(committerdate:short)%09%(subject)", "refs/remotes/origin"],
                                   in: repository)
        branches = refs.output.split(separator: "\n").compactMap { line in
            let parts = line.split(separator: "\t", maxSplits: 2).map(String.init)
            // Pull request heads fetched into origin/pull/* are listed under Pull request instead.
            guard parts.count == 3, parts[0] != "origin/HEAD", parts[0] != "origin", !parts[0].hasPrefix("origin/pull/") else { return nil }
            return RemoteBranch(name: String(parts[0].dropFirst("origin/".count)), date: parts[1], subject: parts[2])
        }
    }

    func loadPullRequests(repository: URL) async {
        pendingLoads += 1
        defer { pendingLoads -= 1 }
        let slug = await Self.githubSlug(repository) ?? "BareMetalVI/BareMetalVI"
        let result = await Shell.run("/bin/bash", ["-c", "exec gh pr list -R \"$1\" --state open --limit 100 --json number,title,headRefName,author,isDraft,updatedAt", "bash", slug])
        guard result.status == 0, let data = result.output.data(using: .utf8),
              let list = try? JSONDecoder().decode([PullRequest].self, from: data) else {
            message = "gh pr list failed (is gh installed and signed in?): " + result.output.suffix(300)
            pullRequests = []
            return
        }
        message = nil
        pullRequests = list
    }

    nonisolated static func githubSlug(_ repository: URL) async -> String? {
        let url = await Shell.git(["remote", "get-url", "origin"], in: repository).output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let range = url.range(of: "github.com[:/]", options: .regularExpression) else { return nil }
        var slug = String(url[range.upperBound...])
        if slug.hasSuffix(".git") { slug.removeLast(4) }
        return slug
    }

    /// Parallel jobs for lift-all.sh: the Jobs setting, capped by memory. Each lift job is a clang
    /// process that peaks at about 1.5-1.9 GB (#807), unlike a cargo job, so the cap keeps 8 GB for
    /// macOS and the launcher and allows 2 GB a job; it never goes below one job.
    nonisolated static func liftJobs(requested: Int, physicalMemory: UInt64) -> Int {
        let gib = Int(physicalMemory >> 30)
        return max(1, min(requested, (gib - 8) / 2))
    }

    /// Fetches the source, creates or moves its worktree, lifts the title, then builds the arm64 host.
    /// Runs in a detached process group locked on `build.lock` so closing the launcher leaves the build
    /// running and reopening reattaches to it.
    func build(_ source: BuildSource, repository: URL, worktreeRoot: URL,
               gameFolder: URL?, jobs: Int, done: @escaping @MainActor () -> Void) {
        guard job == nil else { return }
        let finish: @MainActor () async -> Void = { [weak self] in
            await self?.refresh(repository: repository, worktreeRoot: worktreeRoot)
            done()
        }
        if attachIfRunning(onFinished: finish) { return }

        let jobs = max(1, jobs)
        let memory = ProcessInfo.processInfo.physicalMemory
        let liftJobs = Self.liftJobs(requested: jobs, physicalMemory: memory)
        let worktree: URL = switch source {
        case .worktree(let url): url
        case .branch, .pullRequest: worktreeRoot.appendingPathComponent(source.slug, isDirectory: true)
        }
        let liftKey = worktree.path.replacingOccurrences(of: "/", with: "_")
        let liftDir = liftRoot.appendingPathComponent(liftKey, isDirectory: true)
        let liftStore = liftRoot.appendingPathComponent("store", isDirectory: true)

        let title = "Building \(source.title)"
        let startedAt = Date()
        let initialStep = switch source {
        case .branch, .pullRequest: "Fetching"
        case .worktree: "Starting"
        }

        job = title
        jobStep = initialStep
        jobStarted = startedAt
        jobLog = []
        jobFailed = false
        cancelled = false
        compiled = 0
        expectedCrates = 0
        logOffset = 0
        logPartial = Data()
        compileOffset = -1
        ownedPID = nil
        ownedProcessExited = false
        activePGID = nil
        onJobFinished = finish

        do {
            try FileManager.default.createDirectory(at: stateDirectory, withIntermediateDirectories: true)
            try Self.workerScript.write(to: workerFile, atomically: true, encoding: .utf8)
            try Data().write(to: logFile, options: .atomic)

            let meta = ActiveBuildMetadata(
                id: UUID().uuidString,
                title: title,
                repository: repository.path,
                worktreeRoot: worktreeRoot.path,
                startedAt: startedAt
            )
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            try encoder.encode(meta).write(to: metadataFile, options: .atomic)

            let initialStatus = "state=starting\npid=0\npgid=0\nexpected_crates=0\ncompile_offset=-1\nstep=\(initialStep)\n"
            try initialStatus.write(to: statusFile, atomically: true, encoding: .utf8)

            var env = Shell.environment(extraPath: extraPath)
            env["BMVI_BUILD_STATE_DIR"] = stateDirectory.path
            env["BMVI_BUILD_REPO"] = repository.path
            env["BMVI_BUILD_WORKTREE_ROOT"] = worktreeRoot.path
            env["BMVI_BUILD_WORKTREE"] = worktree.path
            env["BMVI_BUILD_GAME_FOLDER"] = gameFolder?.path ?? ""
            env["BMVI_BUILD_JOBS"] = "\(jobs)"
            env["BMVI_BUILD_LIFT_JOBS"] = "\(liftJobs)"
            env["BMVI_BUILD_MEMORY_GIB"] = "\(memory >> 30)"
            env["BMVI_BUILD_LIFT_DIR"] = liftDir.path
            env["BMVI_BUILD_LIFT_STORE"] = liftStore.path
            env["BMVI_BUILD_FETCH_LOCK_MESSAGE"] = Shell.fetchLockMessage
            switch source {
            case .worktree:
                env["BMVI_BUILD_KIND"] = "worktree"
            case .branch(let name):
                env["BMVI_BUILD_KIND"] = "branch"
                env["BMVI_BUILD_BRANCH"] = name
            case .pullRequest(let number):
                env["BMVI_BUILD_KIND"] = "pullRequest"
                env["BMVI_BUILD_PR"] = "\(number)"
            }

            let pid = try DetachedProcess.spawn(
                executable: "/usr/bin/lockf",
                arguments: ["-t", "0", "-k", lockFile.path, "/bin/bash", workerFile.path],
                environment: env
            )
            ownedPID = pid
            activePGID = pid
            DetachedProcess.reap(pid) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.ownedPID == pid else { return }
                    self.ownedProcessExited = true
                    self.pollBuild()
                }
            }
            startPolling()
        } catch {
            jobLog.append("Could not start: \(error.localizedDescription)")
            jobFailed = true
            jobStep = "Failed: see the log"
            job = nil
            jobStarted = nil
            onJobFinished = nil
        }
    }

    /// Reattaches to a detached build that is still holding `build.lock` (e.g. after reopening the launcher).
    /// Returns true when a running build was found and attached.
    @discardableResult
    func attachIfRunning(onFinished: @escaping @MainActor () async -> Void) -> Bool {
        if job != nil { return true }
        guard DetachedProcess.isLockHeld(at: lockFile) else { return false }

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let meta = (try? Data(contentsOf: metadataFile)).flatMap { try? decoder.decode(ActiveBuildMetadata.self, from: $0) }
        let status = readStatus()

        job = meta?.title ?? "Building"
        jobStarted = meta?.startedAt
        jobStep = (status?.step.isEmpty == false ? status?.step : nil) ?? "Building…"
        expectedCrates = status?.expectedCrates ?? 0
        compileOffset = status?.compileOffset ?? -1
        activePGID = (status?.pgid ?? 0) > 1 ? status?.pgid : nil
        ownedPID = nil
        ownedProcessExited = false
        cancelled = false
        jobFailed = false
        jobLog = []
        compiled = 0
        logOffset = 0
        logPartial = Data()
        onJobFinished = onFinished

        readNewLogBytes(flushPartial: false)
        startPolling()
        return true
    }

    func cancel() {
        guard job != nil else { return }
        cancelled = true
        jobStep = "Cancelling…"
        guard let pgid = activePGID ?? readStatus()?.pgid,
              pgid > 1,
              pgid != getpgrp() else { return }
        let stillAlive = ownedPID != nil ? !ownedProcessExited : DetachedProcess.isLockHeld(at: lockFile)
        guard stillAlive else { return }
        kill(-pgid, SIGINT)
    }

    /// Polls `status.txt`, `build.lock`, and any new bytes appended to `build.log`.
    func pollBuild() {
        guard job != nil else {
            stopPolling()
            return
        }
        // Read status.txt BEFORE scanning new log bytes so compileOffset is up to date before any
        // `Compiling ` line at or past that offset is processed.
        let status = readStatus()
        if let status {
            if status.pgid > 1 { activePGID = status.pgid }
            if status.expectedCrates > 0 { expectedCrates = status.expectedCrates }
            if status.compileOffset >= 0 { compileOffset = status.compileOffset }
            if !status.step.isEmpty && !cancelled {
                jobStep = status.step
            }
        }

        let stillRunning: Bool
        if ownedPID != nil {
            stillRunning = !ownedProcessExited || DetachedProcess.isLockHeld(at: lockFile)
        } else {
            stillRunning = DetachedProcess.isLockHeld(at: lockFile)
        }

        readNewLogBytes(flushPartial: !stillRunning)
        guard !stillRunning else { return }

        // Re-read status.txt and build.log once after lock release to catch the final transition.
        let finalStatus = readStatus() ?? status
        if let finalStatus {
            if finalStatus.expectedCrates > 0 { expectedCrates = finalStatus.expectedCrates }
            if finalStatus.compileOffset >= 0 { compileOffset = finalStatus.compileOffset }
        }
        readNewLogBytes(flushPartial: true)

        stopPolling()
        let succeeded = finalStatus?.state == .succeeded && !cancelled
        let wasCancelled = cancelled || finalStatus?.state == .cancelled
        jobFailed = !succeeded
        jobStep = succeeded ? "Finished" : (wasCancelled ? "Cancelled" : "Failed: see the log")
        job = nil
        jobStarted = nil
        activePGID = nil
        ownedPID = nil
        ownedProcessExited = false

        let finish = onJobFinished
        onJobFinished = nil
        if let finish {
            Task { await finish() }
        }
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(250))
                guard !Task.isCancelled, let self else { break }
                self.pollBuild()
            }
        }
    }

    private func stopPolling() {
        pollTask?.cancel()
        pollTask = nil
    }

    private func readStatus() -> ActiveBuildStatus? {
        guard let text = try? String(contentsOf: statusFile, encoding: .utf8) else { return nil }
        return ActiveBuildStatus.parse(text)
    }

    private func readNewLogBytes(flushPartial: Bool) {
        guard let handle = try? FileHandle(forReadingFrom: logFile) else { return }
        defer { try? handle.close() }
        do {
            try handle.seek(toOffset: logOffset)
            let data = try handle.readToEnd() ?? Data()
            if !data.isEmpty {
                logOffset += UInt64(data.count)
                var lineStart = logOffset - UInt64(data.count) - UInt64(logPartial.count)
                logPartial.append(data)
                var cursor = logPartial.startIndex
                while let newline = logPartial[cursor...].firstIndex(of: 0x0A) {
                    var lineEnd = newline
                    if lineEnd > cursor && logPartial[logPartial.index(before: lineEnd)] == 0x0D {
                        lineEnd = logPartial.index(before: lineEnd)
                    }
                    let line = Shell.stripEscapes(String(decoding: logPartial[cursor..<lineEnd], as: UTF8.self))
                    appendLogLine(line, byteOffset: lineStart)
                    let next = logPartial.index(after: newline)
                    lineStart += UInt64(logPartial.distance(from: cursor, to: next))
                    cursor = next
                }
                if cursor > logPartial.startIndex {
                    logPartial = Data(logPartial[cursor...])
                }
            }
            if flushPartial, !logPartial.isEmpty {
                let lineStart = logOffset - UInt64(logPartial.count)
                let line = Shell.stripEscapes(String(decoding: logPartial, as: UTF8.self))
                appendLogLine(line, byteOffset: lineStart)
                logPartial.removeAll(keepingCapacity: false)
            }
            if jobLog.count > 4000 {
                jobLog.removeFirst(jobLog.count - 3500)
            }
        } catch {}
    }

    private func appendLogLine(_ line: String, byteOffset: UInt64) {
        jobLog.append(line)
        if compileOffset >= 0, byteOffset >= UInt64(compileOffset),
           line.trimmingCharacters(in: .whitespaces).hasPrefix("Compiling ") {
            compiled += 1
        }
    }

    /// Static bash worker executed under `/usr/bin/lockf` in a detached session.
    /// Parameters arrive via `BMVI_BUILD_*` environment variables and are unset before invoking build tools.
    private static let workerScript = #"""
#!/bin/bash
set -u

STATE_DIR="${BMVI_BUILD_STATE_DIR:?}"
KIND="${BMVI_BUILD_KIND:?}"
BRANCH="${BMVI_BUILD_BRANCH:-}"
PR="${BMVI_BUILD_PR:-}"
REPO="${BMVI_BUILD_REPO:?}"
WORKTREE_ROOT="${BMVI_BUILD_WORKTREE_ROOT:?}"
WORKTREE="${BMVI_BUILD_WORKTREE:?}"
GAME_FOLDER="${BMVI_BUILD_GAME_FOLDER:-}"
JOBS="${BMVI_BUILD_JOBS:?}"
LIFT_JOBS="${BMVI_BUILD_LIFT_JOBS:?}"
MEMORY_GIB="${BMVI_BUILD_MEMORY_GIB:-0}"
LIFT_DIR="${BMVI_BUILD_LIFT_DIR:?}"
LIFT_STORE="${BMVI_BUILD_LIFT_STORE:?}"
FETCH_LOCK_MESSAGE="${BMVI_BUILD_FETCH_LOCK_MESSAGE:?}"

unset BMVI_BUILD_STATE_DIR BMVI_BUILD_KIND BMVI_BUILD_BRANCH BMVI_BUILD_PR \
      BMVI_BUILD_REPO BMVI_BUILD_WORKTREE_ROOT BMVI_BUILD_WORKTREE \
      BMVI_BUILD_GAME_FOLDER BMVI_BUILD_JOBS BMVI_BUILD_LIFT_JOBS \
      BMVI_BUILD_MEMORY_GIB BMVI_BUILD_LIFT_DIR BMVI_BUILD_LIFT_STORE \
      BMVI_BUILD_FETCH_LOCK_MESSAGE

LOG="$STATE_DIR/build.log"
STATUS="$STATE_DIR/status.txt"
FETCH_TMP="$STATE_DIR/fetch.$$.log"
exec >> "$LOG" 2>&1

PGID=$(/bin/ps -o pgid= -p $$ | /usr/bin/tr -d ' \t\n')
EXPECTED_CRATES=0
COMPILE_OFFSET=-1
FINALIZED=0

write_status() {
  local tmp="$STATUS.tmp.$$"
  {
    printf 'state=%s\n' "$1"
    printf 'pid=%s\n' "$$"
    printf 'pgid=%s\n' "$PGID"
    printf 'expected_crates=%s\n' "$EXPECTED_CRATES"
    printf 'compile_offset=%s\n' "$COMPILE_OFFSET"
    printf 'step=%s\n' "$2"
  } > "$tmp" && /bin/mv -f "$tmp" "$STATUS"
}

finish_status() {
  if [[ $FINALIZED -eq 0 ]]; then
    FINALIZED=1
    write_status "$1" "$2"
  fi
}

on_cancel() {
  trap '' INT TERM
  finish_status cancelled "Cancelled"
  exit 130
}

on_exit() {
  local rc=$?
  /bin/rm -f "$FETCH_TMP"
  if [[ $FINALIZED -eq 0 ]]; then
    if [[ $rc -eq 0 ]]; then
      finish_status succeeded "Finished"
    else
      finish_status failed "Failed: see the log"
    fi
  fi
}

trap on_cancel INT TERM
trap on_exit EXIT

write_status running "Starting"

log_cmd() {
  printf '$'
  local arg
  for arg in "$@"; do
    printf ' %s' "$arg"
  done
  printf '\n'
}

run_step() {
  local dir="$1"
  shift
  log_cmd "$@"
  local rc=0
  if [[ -n "$dir" ]]; then
    (cd "$dir" && exec "$@") || rc=$?
  else
    "$@" || rc=$?
  fi
  if [[ $rc -eq 0 ]]; then
    echo "(done)"
  else
    echo "(exit code $rc)"
  fi
  return $rc
}

run_fetch() {
  log_cmd /usr/bin/git -C "$REPO" -c core.filesRefLockTimeout=5000 fetch "$@"
  local rc=0
  LC_ALL=C /usr/bin/git -C "$REPO" -c core.filesRefLockTimeout=5000 fetch "$@" >"$FETCH_TMP" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]] && /usr/bin/awk '/cannot lock ref / && /\.lock/ && /File exists/ { f=1 } END { exit !f }' "$FETCH_TMP"; then
    echo "$FETCH_LOCK_MESSAGE"
  else
    /bin/cat "$FETCH_TMP"
  fi
  /bin/rm -f "$FETCH_TMP"
  if [[ $rc -eq 0 ]]; then
    echo "(done)"
  else
    echo "(exit code $rc)"
  fi
  return $rc
}

resolve_toolchain_bin() {
  local file="$1/rust-toolchain.toml"
  [[ -f "$file" ]] || return 1
  local channel
  channel=$(/usr/bin/awk -F '"' '/^[[:space:]]*channel[[:space:]]*=/ { print $2; exit }' "$file")
  [[ -n "$channel" ]] || return 1
  local sysroot
  sysroot=$(cd "$1" && rustup run "$channel" rustc --print sysroot 2>/dev/null | /usr/bin/tr -d '\r\n')
  [[ "$sysroot" == /* ]] || return 1
  printf '%s/bin' "$sysroot"
}

if [[ "$KIND" == "branch" || "$KIND" == "pullRequest" ]]; then
  write_status running "Fetching"
  if [[ "$KIND" == "pullRequest" ]]; then
    REF="refs/launcher/pr-$PR"
    run_fetch origin "+pull/$PR/head:$REF" || exit 1
  else
    REF="origin/$BRANCH"
    run_fetch origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH" || exit 1
  fi
  write_status running "Preparing the worktree"
  if [[ -e "$WORKTREE" ]]; then
    wt_status=$(/usr/bin/git -C "$WORKTREE" status --porcelain --untracked-files=no 2>&1) || {
      echo "The worktree $WORKTREE has local changes; it is left as it is. Commit or discard them first."
      exit 1
    }
    if [[ -n "$wt_status" ]]; then
      echo "The worktree $WORKTREE has local changes; it is left as it is. Commit or discard them first."
      exit 1
    fi
    run_step "" /usr/bin/git -C "$WORKTREE" checkout --detach "$REF" || exit 1
  else
    /bin/mkdir -p "$WORKTREE_ROOT"
    run_step "" /usr/bin/git -C "$REPO" worktree add --detach "$WORKTREE" "$REF" || exit 1
  fi
fi

if TOOLCHAIN_BIN=$(resolve_toolchain_bin "$WORKTREE"); then
  export PATH="$TOOLCHAIN_BIN:$PATH"
else
  echo "Could not find the pinned toolchain with rustup; using cargo from PATH (run tools/macos/native-setup.sh once)."
fi

if [[ -f "$WORKTREE/Cargo.lock" ]]; then
  EXPECTED_CRATES=$(/usr/bin/awk 'NR > 1 && /^name = / { n++ } END { print n + 0 }' "$WORKTREE/Cargo.lock")
fi

if [[ -z "$GAME_FOLDER" ]]; then
  echo "A build lifts the title from your game folder: choose it on the Play page first."
  exit 1
fi

if [[ ! -s "$WORKTREE/tools/macos/lift-all.sh" ]] || ! /usr/bin/grep -Fq -- '--lifted' "$WORKTREE/tools/macos/run-native.sh" 2>/dev/null; then
  echo "This checkout predates the arm64 path (tools/macos/lift-all.sh and run-native.sh --lifted) and ran only under Rosetta, which the launcher no longer runs."
  exit 1
fi

LIFT_STORE_SUPPORTED=0
if /usr/bin/grep -Fq -- '--store <root> --link <path>' "$WORKTREE/tools/macos/lift-all.sh" 2>/dev/null; then
  LIFT_STORE_SUPPORTED=1
fi

write_status running "Lifting the title (the first lift takes about 40 minutes; a lift another build already made is reused)"
if [[ $LIFT_STORE_SUPPORTED -eq 1 ]]; then
  /bin/mkdir -p "$(/usr/bin/dirname "$LIFT_DIR")"
else
  /bin/mkdir -p "$LIFT_DIR"
fi

if [[ "$LIFT_JOBS" -lt "$JOBS" ]]; then
  echo "Lifting with $LIFT_JOBS of $JOBS jobs: each lift job needs about 2 GB and this Mac has $MEMORY_GIB GB."
fi

if [[ $LIFT_STORE_SUPPORTED -eq 1 ]]; then
  run_step "$WORKTREE" /usr/bin/nice -n 15 /bin/bash tools/macos/lift-all.sh "$GAME_FOLDER" --store "$LIFT_STORE" --link "$LIFT_DIR" "$LIFT_JOBS" || exit 1
else
  run_step "$WORKTREE" /usr/bin/nice -n 15 /bin/bash tools/macos/lift-all.sh "$GAME_FOLDER" "$LIFT_DIR" "$LIFT_JOBS" || exit 1
fi

COMPILE_OFFSET=$(/usr/bin/wc -c < "$LOG" | /usr/bin/tr -d ' \t\n')
write_status running "Compiling (arm64)"
run_step "$WORKTREE" /usr/bin/nice -n 15 cargo build --release --locked -j "$JOBS" -p baremetal || exit 1

finish_status succeeded "Finished"
exit 0
"""#
}
