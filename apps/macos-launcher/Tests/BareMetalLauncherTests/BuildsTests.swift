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
}
