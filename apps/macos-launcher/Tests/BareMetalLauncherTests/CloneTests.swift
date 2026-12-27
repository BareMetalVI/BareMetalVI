import XCTest
@testable import BareMetalLauncher

/// The checkout these tests lie in.
let testedRepository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../..").standardizedFileURL

final class CloneTests: XCTestCase {
    /// A stopped download leaves no clone behind, and the next try works.
    @MainActor
    func testOnlyACompleteCloneIsKept() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let origin = root.appendingPathComponent("origin"), target = root.appendingPathComponent("repository")
        try FileManager.default.createDirectory(at: origin, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = BuildStore()

        let missing = await store.clone(root.appendingPathComponent("nothing").path, into: target)
        XCTAssertFalse(missing)
        XCTAssertFalse(Shell.isRepository(target))

        await Shell.git(["init", "-b", "main"], in: origin)
        await Shell.git(["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "--allow-empty", "-m", "one"], in: origin)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("repository.part"), withIntermediateDirectories: false)
        let made = await store.clone(origin.path, into: target)
        XCTAssertTrue(made)
        XCTAssertTrue(Shell.isRepository(target))
        let ref = await Shell.git(["rev-parse", "--verify", "origin/main"], in: target)
        XCTAssertEqual(ref.status, 0)
    }

    func testTheRepositoryIsTheOneAroundTheApp() {
        let app = testedRepository.appendingPathComponent("apps/macos-launcher/build/BareMetalVI Launcher.app")
        XCTAssertEqual(Shell.repository(around: app)?.path, testedRepository.path)
        XCTAssertNil(Shell.repository(around: URL(fileURLWithPath: "/Applications/BareMetalVI Launcher.app")))
    }

    func testAMissingConverterIsNamed() async {
        let text = await Shell.missingTool(converter: "/nowhere/converter.dylib")
        XCTAssertNotNil(text)
    }

    /// The whole way of a Mac that has only the app: downloads and builds Main. Slow, and it needs an empty home:
    /// CFFIXED_USER_HOME=<empty folder> BMVI_FRESH=1 swift test --filter testAFreshMacGetsMain
    @MainActor
    func testAFreshMacGetsMain() async throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["BMVI_FRESH"] == "1")
        XCTAssertFalse(FileManager.default.fileExists(atPath: Shell.ownRepository.path))
        let model = AppModel()
        model.settings.data.repository = Shell.ownRepository.path
        XCTAssertNil(model.selectedBuild)
        model.use(.main)
        while model.builds.job != nil || model.gettingChannel != nil { try await Task.sleep(for: .seconds(1)) }
        XCTAssertFalse(model.builds.jobFailed, model.builds.jobLog.suffix(20).joined(separator: "\n"))
        XCTAssertEqual(model.channel, .main)
        XCTAssertEqual(model.selectedBuild?.isRunnable, true)
    }
}
