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
}
