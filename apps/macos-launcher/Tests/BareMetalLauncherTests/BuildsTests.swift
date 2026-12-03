import XCTest
@testable import BareMetalLauncher

final class BuildsTests: XCTestCase {
    private let gib: UInt64 = 1 << 30

    func testLiftJobsFollowTheJobsSettingWhenMemoryAllows() {
        // #807: an M1 Max with 32 GB set to 10 jobs lifted with 3.
        XCTAssertEqual(BuildStore.liftJobs(requested: 10, physicalMemory: 32 * gib), 10)
        XCTAssertEqual(BuildStore.liftJobs(requested: 12, physicalMemory: 48 * gib), 12)
        XCTAssertEqual(BuildStore.liftJobs(requested: 3, physicalMemory: 48 * gib), 3)
        XCTAssertEqual(BuildStore.liftJobs(requested: 1, physicalMemory: 16 * gib), 1)
    }

    func testLiftJobsAreCappedByMemory() {
        // 8 GB kept back, then 2 GB a job.
        XCTAssertEqual(BuildStore.liftJobs(requested: 6, physicalMemory: 16 * gib), 4)
        XCTAssertEqual(BuildStore.liftJobs(requested: 12, physicalMemory: 18 * gib), 5)
        XCTAssertEqual(BuildStore.liftJobs(requested: 12, physicalMemory: 24 * gib), 8)
    }

    func testLiftJobsNeverDropBelowOne() {
        XCTAssertEqual(BuildStore.liftJobs(requested: 6, physicalMemory: 8 * gib), 1)
        XCTAssertEqual(BuildStore.liftJobs(requested: 6, physicalMemory: 4 * gib), 1)
        XCTAssertEqual(BuildStore.liftJobs(requested: 0, physicalMemory: 48 * gib), 1)
    }

    // #816: a checkout whose lift-all.sh has the store mode shares lifts through the store.
    func testLiftArgumentsUseTheStoreWhenTheCheckoutHasIt() {
        let game = URL(fileURLWithPath: "/games/title")
        let lift = URL(fileURLWithPath: "/support/lift/_checkout")
        let store = URL(fileURLWithPath: "/support/lift/store")
        XCTAssertEqual(BuildInfo.liftArguments(game: game, lift: lift, store: store, storeSupported: true, jobs: 6),
                       ["tools/macos/lift-all.sh", "/games/title", "--store", "/support/lift/store",
                        "--link", "/support/lift/_checkout", "6"])
        XCTAssertEqual(BuildInfo.liftArguments(game: game, lift: lift, store: store, storeSupported: false, jobs: 3),
                       ["tools/macos/lift-all.sh", "/games/title", "/support/lift/_checkout", "3"])
    }

    func testInspectFindsTheStoreModeInThisRepositorysScript() async throws {
        // The detection must match the usage line of the real script, not a copy of it.
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let script = try String(contentsOf: repository.appendingPathComponent("tools/macos/lift-all.sh"), encoding: .utf8)

        for (liftAll, expected) in [(script, true), ("# Usage: tools/macos/lift-all.sh <game folder> <lift dir> [jobs]\n", false)] {
            let checkout = FileManager.default.temporaryDirectory
                .appendingPathComponent("launcher-inspect-\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: checkout) }
            let tools = checkout.appendingPathComponent("tools/macos", isDirectory: true)
            try FileManager.default.createDirectory(at: tools, withIntermediateDirectories: true)
            try "[workspace]\n".write(to: checkout.appendingPathComponent("Cargo.toml"), atomically: true, encoding: .utf8)
            try "#   --lifted DIR\n".write(to: tools.appendingPathComponent("run-native.sh"), atomically: true, encoding: .utf8)
            try liftAll.write(to: tools.appendingPathComponent("lift-all.sh"), atomically: true, encoding: .utf8)

            let info = await BuildStore.inspect(checkout, branch: nil, managed: false)
            XCTAssertEqual(info?.sourceSupportsArm64, true)
            XCTAssertEqual(info?.liftStoreSupported, expected)
        }
    }

    func testActiveBuildStatusParsesAllFieldsAndKeepsEqualsInStep() {
        let raw = """
        state=running
        pid=1234
        pgid=5678
        expected_crates=42
        compile_offset=1024
        step=Compiling (arm64, flags=release)
        """
        let parsed = ActiveBuildStatus.parse(raw)
        XCTAssertEqual(parsed.state, .running)
        XCTAssertEqual(parsed.pid, 1234)
        XCTAssertEqual(parsed.pgid, 5678)
        XCTAssertEqual(parsed.expectedCrates, 42)
        XCTAssertEqual(parsed.compileOffset, 1024)
        XCTAssertEqual(parsed.step, "Compiling (arm64, flags=release)")
    }

    private func waitUntil(timeout: TimeInterval = 10, _ condition: @MainActor () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if await condition() { return true }
            try? await Task.sleep(for: .milliseconds(50))
        }
        return await condition()
    }

    /// Creates a minimal fake arm64 checkout, game folder, and fake `cargo` binary on PATH.
    private func makeFakeBuildFixture(liftScript: String, cargoScript: String) throws -> (root: URL, checkout: URL, game: URL, bin: URL, stateDir: URL, liftRoot: URL) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("launcher-detached-build-\(UUID().uuidString)", isDirectory: true)
        let checkout = root.appendingPathComponent("checkout", isDirectory: true)
        let tools = checkout.appendingPathComponent("tools/macos", isDirectory: true)
        let game = root.appendingPathComponent("game", isDirectory: true)
        let bin = root.appendingPathComponent("bin", isDirectory: true)
        let stateDir = root.appendingPathComponent("state", isDirectory: true)
        let liftRoot = root.appendingPathComponent("lift", isDirectory: true)

        try FileManager.default.createDirectory(at: tools, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: game, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: checkout.appendingPathComponent(".git", isDirectory: true), withIntermediateDirectories: true)

        try "[workspace]\n".write(to: checkout.appendingPathComponent("Cargo.toml"), atomically: true, encoding: .utf8)
        let lock = """
        # Cargo.lock
        [[package]]
        name = "one"
        [[package]]
        name = "two"
        [[package]]
        name = "three"
        [[package]]
        name = "four"
        [[package]]
        name = "five"
        """
        try lock.write(to: checkout.appendingPathComponent("Cargo.lock"), atomically: true, encoding: .utf8)
        try "# --lifted DIR\n".write(to: tools.appendingPathComponent("run-native.sh"), atomically: true, encoding: .utf8)
        try liftScript.write(to: tools.appendingPathComponent("lift-all.sh"), atomically: true, encoding: .utf8)

        let cargoURL = bin.appendingPathComponent("cargo")
        try cargoScript.write(to: cargoURL, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cargoURL.path)

        return (root, checkout, game, bin, stateDir, liftRoot)
    }

    @MainActor
    func testDetachedBuildSurvivesStoreCloseAndReattachesUntilCompletion() async throws {
        let sentinelRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("launcher-sentinels-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: sentinelRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sentinelRoot) }

        let liftStarted = sentinelRoot.appendingPathComponent("lift-started")
        let continueLift = sentinelRoot.appendingPathComponent("continue-lift")
        let compileStarted = sentinelRoot.appendingPathComponent("compile-started")
        let finishCompile = sentinelRoot.appendingPathComponent("finish-compile")

        let liftScript = """
        #!/bin/bash
        # Usage: tools/macos/lift-all.sh <game folder> --store <root> --link <path> [jobs]
        echo "   Compiling baremetal-recomp v0.1.0"
        echo "lift-line-before-close"
        touch "\(liftStarted.path)"
        while [[ ! -f "\(continueLift.path)" ]]; do sleep 0.05; done
        echo "lift-finished"
        """
        let cargoScript = """
        #!/bin/bash
        echo "   Compiling crate-a v0.1.0"
        touch "\(compileStarted.path)"
        while [[ ! -f "\(finishCompile.path)" ]]; do sleep 0.05; done
        echo "   Compiling crate-b v0.1.0"
        echo "   Compiling baremetal v0.1.0"
        """

        let fixture = try makeFakeBuildFixture(liftScript: liftScript, cargoScript: cargoScript)
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        var store1: BuildStore? = BuildStore()
        store1?.stateDirectory = fixture.stateDir
        store1?.liftRoot = fixture.liftRoot
        store1?.extraPath = [fixture.bin.path]

        store1?.build(.worktree(fixture.checkout), repository: fixture.checkout,
                      worktreeRoot: fixture.root, gameFolder: fixture.game, jobs: 2) {}

        let reachedLift = await waitUntil {
            FileManager.default.fileExists(atPath: liftStarted.path) &&
            (store1?.jobStep.hasPrefix("Lifting") == true)
        }
        XCTAssertTrue(reachedLift, "build should enter the lift step")
        XCTAssertEqual(store1?.expectedCrates, 5)
        XCTAssertEqual(store1?.compiled, 0, "Compiling lines during lift must not count toward arm64 crates")

        let lockFile = fixture.stateDir.appendingPathComponent("build.lock")
        // Simulate closing the launcher while the build is in progress.
        store1 = nil
        XCTAssertTrue(DetachedProcess.isLockHeld(at: lockFile), "build must stay alive after the store closes")

        // Advance from lift into cargo build while no launcher is open.
        try Data().write(to: continueLift)
        let reachedCompile = await waitUntil { FileManager.default.fileExists(atPath: compileStarted.path) }
        XCTAssertTrue(reachedCompile, "detached build must continue from lift into cargo while launcher is closed")
        XCTAssertTrue(DetachedProcess.isLockHeld(at: lockFile))

        // Simulate reopening the launcher mid-compile.
        let store2 = BuildStore()
        store2.stateDirectory = fixture.stateDir
        store2.liftRoot = fixture.liftRoot
        var finishedCalled = false
        let attached = store2.attachIfRunning { finishedCalled = true }

        XCTAssertTrue(attached, "reopening the launcher must reattach to a still-running build")
        XCTAssertEqual(store2.job, "Building \(fixture.checkout.lastPathComponent)")
        XCTAssertNotNil(store2.jobStarted)
        XCTAssertEqual(store2.jobStep, "Compiling (arm64)")
        XCTAssertEqual(store2.expectedCrates, 5)
        XCTAssertEqual(store2.compiled, 1, "must count crate-a from cargo but ignore baremetal-recomp from lift")
        XCTAssertTrue(store2.jobLog.contains("lift-line-before-close"))
        XCTAssertTrue(store2.jobLog.contains("   Compiling crate-a v0.1.0"))

        // Let cargo finish and verify completion propagates to the reattached store.
        try Data().write(to: finishCompile)
        let completed = await waitUntil { store2.job == nil && finishedCalled }
        XCTAssertTrue(completed, "reattached store must detect completion and run its finish callback")
        XCTAssertFalse(store2.jobFailed)
        XCTAssertEqual(store2.jobStep, "Finished")
        XCTAssertEqual(store2.compiled, 3)
        XCTAssertFalse(DetachedProcess.isLockHeld(at: lockFile))

        // Reopening the launcher after the build has finished must NOT show a build running.
        let store3 = BuildStore()
        store3.stateDirectory = fixture.stateDir
        XCTAssertFalse(store3.attachIfRunning {})
        XCTAssertNil(store3.job)
    }

    @MainActor
    func testStaleRunningStatusWithoutHeldLockDoesNotAttach() throws {
        let stateDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("launcher-stale-build-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: stateDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: stateDir) }

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let meta = ActiveBuildMetadata(id: "stale", title: "Building branch main",
                                       repository: "/tmp/repo", worktreeRoot: "/tmp/wt", startedAt: Date())
        try encoder.encode(meta).write(to: stateDir.appendingPathComponent("meta.json"))
        try "state=running\npid=99999\npgid=99999\nexpected_crates=10\ncompile_offset=-1\nstep=Compiling (arm64)\n"
            .write(to: stateDir.appendingPathComponent("status.txt"), atomically: true, encoding: .utf8)
        try Data().write(to: stateDir.appendingPathComponent("build.lock"))

        let store = BuildStore()
        store.stateDirectory = stateDir
        XCTAssertFalse(store.attachIfRunning {}, "an unheld lock must not falsely report a running build")
        XCTAssertNil(store.job)
    }

    @MainActor
    func testCancellingReattachedBuildStopsProcessGroupAndMarksCancelled() async throws {
        let sentinelRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("launcher-cancel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: sentinelRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sentinelRoot) }

        let ready = sentinelRoot.appendingPathComponent("ready")
        let childPidFile = sentinelRoot.appendingPathComponent("child.pid")
        let liftScript = """
        #!/bin/bash
        # Usage: tools/macos/lift-all.sh <game folder> --store <root> --link <path> [jobs]
        echo $$ > "\(childPidFile.path)"
        touch "\(ready.path)"
        /bin/sleep 30
        """
        let fixture = try makeFakeBuildFixture(liftScript: liftScript, cargoScript: "#!/bin/bash\nexit 0\n")
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        var store1: BuildStore? = BuildStore()
        store1?.stateDirectory = fixture.stateDir
        store1?.liftRoot = fixture.liftRoot
        store1?.extraPath = [fixture.bin.path]
        store1?.build(.worktree(fixture.checkout), repository: fixture.checkout,
                      worktreeRoot: fixture.root, gameFolder: fixture.game, jobs: 2) {}

        let started = await waitUntil { FileManager.default.fileExists(atPath: ready.path) }
        XCTAssertTrue(started)

        // Close first launcher instance, reopen, and cancel from the reattached store.
        store1 = nil
        let store2 = BuildStore()
        store2.stateDirectory = fixture.stateDir
        var finishedCalled = false
        XCTAssertTrue(store2.attachIfRunning { finishedCalled = true })

        store2.cancel()
        let cancelled = await waitUntil(timeout: 5) { store2.job == nil && finishedCalled }
        XCTAssertTrue(cancelled, "cancelling a reattached build must finish promptly")
        XCTAssertTrue(store2.jobFailed)
        XCTAssertEqual(store2.jobStep, "Cancelled")
        XCTAssertFalse(DetachedProcess.isLockHeld(at: fixture.stateDir.appendingPathComponent("build.lock")))

        if let pidText = try? String(contentsOf: childPidFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
           let childPid = Int32(pidText) {
            XCTAssertNotEqual(kill(childPid, 0), 0, "lift subprocess must not remain alive after cancel")
        }
    }

    @MainActor
    func testAppModelReflectsRunningBuildInLaunchProblemAndRepositoryGuard() throws {
        let repo = FileManager.default.temporaryDirectory
            .appendingPathComponent("launcher-model-repo-\(UUID().uuidString)", isDirectory: true)
        let tools = repo.appendingPathComponent("tools/macos", isDirectory: true)
        try FileManager.default.createDirectory(at: tools, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: repo.appendingPathComponent(".git", isDirectory: true), withIntermediateDirectories: true)
        try "[workspace]\n".write(to: repo.appendingPathComponent("Cargo.toml"), atomically: true, encoding: .utf8)
        try "# --lifted\n".write(to: tools.appendingPathComponent("run-native.sh"), atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: repo) }

        let settings = SettingsStore(persisting: false)
        settings.data.repository = repo.path
        settings.data.gameFolder = "/tmp/fake-game"
        let model = AppModel(settings: settings, firstRunDemo: false)
        model.gameFolderChecked = ("/tmp/fake-game", true)

        XCTAssertTrue(model.canChangeRepository)
        XCTAssertEqual(model.launchProblem, LaunchProblem(text: "No build yet.", page: .builds))

        model.builds.job = "Building branch main"
        XCTAssertFalse(model.canChangeRepository)
        XCTAssertEqual(model.launchProblem, LaunchProblem(text: "Build in progress.", page: .builds))
    }

    @MainActor
    func testDetachedBuildFailureSetsJobFailedAndLogsExitCode() async throws {
        let liftScript = """
        #!/bin/bash
        # Usage: tools/macos/lift-all.sh <game folder> --store <root> --link <path> [jobs]
        echo "lift ok"
        """
        let cargoScript = """
        #!/bin/bash
        echo "error: build broke"
        exit 2
        """
        let fixture = try makeFakeBuildFixture(liftScript: liftScript, cargoScript: cargoScript)
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        let store = BuildStore()
        store.stateDirectory = fixture.stateDir
        store.liftRoot = fixture.liftRoot
        store.extraPath = [fixture.bin.path]

        var doneCalled = false
        store.build(.worktree(fixture.checkout), repository: fixture.checkout,
                    worktreeRoot: fixture.root, gameFolder: fixture.game, jobs: 2) {
            doneCalled = true
        }

        let finished = await waitUntil { store.job == nil && doneCalled }
        XCTAssertTrue(finished)
        XCTAssertTrue(store.jobFailed)
        XCTAssertEqual(store.jobStep, "Failed: see the log")
        XCTAssertTrue(store.jobLog.contains("error: build broke"))
        XCTAssertTrue(store.jobLog.contains("(exit code 2)"))
    }

    @MainActor
    func testBuildAttachesInsteadOfClobberingWhenLockIsAlreadyHeld() async throws {
        let sentinelRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("launcher-attach-guard-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: sentinelRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sentinelRoot) }

        let ready = sentinelRoot.appendingPathComponent("ready")
        let release = sentinelRoot.appendingPathComponent("release")
        let liftScript = """
        #!/bin/bash
        # Usage: tools/macos/lift-all.sh <game folder> --store <root> --link <path> [jobs]
        echo "first-build-marker"
        touch "\(ready.path)"
        while [[ ! -f "\(release.path)" ]]; do sleep 0.05; done
        """
        let fixture = try makeFakeBuildFixture(liftScript: liftScript, cargoScript: "#!/bin/bash\nexit 0\n")
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        var store1: BuildStore? = BuildStore()
        store1?.stateDirectory = fixture.stateDir
        store1?.liftRoot = fixture.liftRoot
        store1?.extraPath = [fixture.bin.path]
        store1?.build(.worktree(fixture.checkout), repository: fixture.checkout,
                      worktreeRoot: fixture.root, gameFolder: fixture.game, jobs: 2) {}

        let started = await waitUntil { FileManager.default.fileExists(atPath: ready.path) }
        XCTAssertTrue(started)
        store1 = nil

        // A second BuildStore trying to start a different build must reattach to the running one instead of overwriting it.
        let store2 = BuildStore()
        store2.stateDirectory = fixture.stateDir
        store2.liftRoot = fixture.liftRoot
        var doneCalled = false
        store2.build(.branch("other-branch"), repository: fixture.checkout,
                     worktreeRoot: fixture.root, gameFolder: fixture.game, jobs: 2) {
            doneCalled = true
        }

        XCTAssertEqual(store2.job, "Building \(fixture.checkout.lastPathComponent)")
        XCTAssertTrue(store2.jobLog.contains("first-build-marker"))

        try Data().write(to: release)
        let finished = await waitUntil { store2.job == nil && doneCalled }
        XCTAssertTrue(finished)
        XCTAssertFalse(store2.jobFailed)
    }
}
