import XCTest
@testable import BareMetalLauncher

final class RunGuardsTests: XCTestCase {
    // The lock the repository documents for terminal runs (AGENTS.md): the launcher must take the
    // same file, or its runs would not exclude lockf-wrapped terminal runs.
    func testSharedLockPathIsTheDocumentedGameLock() {
        XCTAssertEqual(GameLock.sharedPath, "/tmp/baremetal-game.lock")
    }

    func testLockRefusesASecondHolderAndReleaseLetsTheNextRunStart() throws {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("bm-gamelock-test-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: path) }

        // One reference only (the tuple is a value), so nil-ing the slot releases the lock.
        var first: GameLock? = GameLock.acquire(path: path).lock
        XCTAssertNotNil(first, "a fresh lock file must be acquirable")
        XCTAssertTrue(first?.isHeld == true)

        // A second holder is refused — even from the same process, so the launcher's own
        // second Play while a run is going cannot take the lock either.
        guard let refusal = GameLock.acquire(path: path).message else {
            return XCTFail("a held game lock must refuse a second holder")
        }
        XCTAssertTrue(refusal.contains(path), "the refusal should name the lock: \(refusal)")

        first = nil
        guard let second = GameLock.acquire(path: path).lock else {
            return XCTFail("a released game lock must be acquirable again")
        }
        XCTAssertTrue(second.isHeld)
        second.release()
    }

    @MainActor
    func testLaunchRefusesWhileTheGameLockIsHeld() {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("bm-gamelock-test-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        guard let lock = GameLock.acquire(path: path).lock else {
            return XCTFail("the test could not take the lock")
        }
        defer { lock.release() }

        let runner = GameRunner()
        runner.lockPath = path
        let build = BuildInfo(path: URL(fileURLWithPath: "/tmp/bm-build"), branch: "main", commit: "abc1234",
                              subject: "test", commitDate: nil, arm64Built: Date(),
                              sourceSupportsArm64: true, managed: false)
        let store = SettingsStore(persisting: false)
        runner.launch(.init(build: build, gameFolder: URL(fileURLWithPath: "/tmp/bm-game"), console: nil,
                            switches: [:], presetName: "Play", protectGameFolder: false, captureEvery: nil,
                            dataDirectory: nil, cacheDirectory: nil), store: store)

        XCTAssertEqual(runner.state, .finished(-1))
        XCTAssertEqual(runner.phase, "Not started")
        XCTAssertTrue(runner.output.contains(where: { $0.contains("game lock") }),
                      "the refusal should reach the run's output: \(runner.output)")
        XCTAssertNil(runner.record, "a refused launch is not a run")
        XCTAssertTrue(store.history.isEmpty, "a refused launch is not recorded in the history")
    }

    /// The other half of the guard: while the launcher holds the lock, a terminal run wrapped in
    /// the documented lockf command must refuse instead of starting a second game.
    func testLockfWrappedTerminalRunRefusesWhileTheLauncherHoldsTheLock() async {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("bm-gamelock-test-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        guard let lock = GameLock.acquire(path: path).lock else {
            return XCTFail("the test could not take the lock")
        }
        defer { lock.release() }

        // lockf(1) opens the file with O_EXLOCK; -k blocks until free, -t 1 caps the wait so a
        // refusal comes back fast instead of hanging the suite.
        let result = await Shell.run("/usr/bin/lockf", ["-t", "1", "-k", path, "/usr/bin/true"])
        XCTAssertNotEqual(result.status, 0,
                          "lockf must refuse while the launcher holds the lock: \(result.output)")
    }

    func testLaunchHoldsAppNapOffUnlessTheSwitchesPageOverridesIt() {
        var data = SettingsData()
        XCTAssertEqual(data.launchSwitches["BAREMETAL_NATIVE_NO_APPNAP"], "1")

        data.switchValues["BAREMETAL_NATIVE_NO_APPNAP"] = "0"
        XCTAssertEqual(data.launchSwitches["BAREMETAL_NATIVE_NO_APPNAP"], "0")

        data.switchValues.removeValue(forKey: "BAREMETAL_NATIVE_NO_APPNAP")
        XCTAssertEqual(data.launchSwitches["BAREMETAL_NATIVE_NO_APPNAP"], "1")
    }
}
