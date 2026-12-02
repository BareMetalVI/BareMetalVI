import XCTest
@testable import BareMetalLauncher

final class RecommendTests: XCTestCase {
    private let gib: UInt64 = 1 << 30

    func testA16GBBaseChipGetsLeanMemoryAndTheSmallestPicture() {
        let r = MacRecommendation.make(physicalMemory: 16 * gib, gpuCores: 10)
        XCTAssertEqual(r.console, .automatic)
        XCTAssertEqual(r.quality, .performance)
        XCTAssertEqual(r.memory, .lean)
        XCTAssertFalse(r.rayTracing)
        XCTAssertEqual(r.warmup, .smooth)
        XCTAssertTrue(r.reasons[0].contains("Series S"))
    }

    func testAProChipWith36GBKeepsStandardMemoryAndThe720pPicture() {
        let r = MacRecommendation.make(physicalMemory: 36 * gib, gpuCores: 18)
        XCTAssertEqual(r.quality, .performance)
        XCTAssertEqual(r.memory, .standard)
        XCTAssertTrue(r.reasons[0].contains("Series X"))
    }

    func testAMaxChipGetsTheMiddlePicture() {
        let r = MacRecommendation.make(physicalMemory: 64 * gib, gpuCores: 40)
        XCTAssertEqual(r.quality, .balanced)
        XCTAssertEqual(r.memory, .standard)
    }

    func testAnUnknownGPUCoreCountStaysOnTheSmallestPicture() {
        let r = MacRecommendation.make(physicalMemory: 32 * gib, gpuCores: nil)
        XCTAssertEqual(r.quality, .performance)
        XCTAssertTrue(r.reasons[1].contains("unknown"))
    }

    func testApplyingKeepsTheTestersAudioOverlayAndWindow() {
        var quick = QuickSettings()
        quick.mute = true
        quick.hud = true
        quick.windowMode = .fullscreen
        quick.rayTracing = true
        quick.quality = .quality
        let applied = MacRecommendation.make(physicalMemory: 16 * gib, gpuCores: 10).applied(to: quick)
        XCTAssertTrue(applied.mute)
        XCTAssertTrue(applied.hud)
        XCTAssertEqual(applied.windowMode, .fullscreen)
        XCTAssertFalse(applied.rayTracing)
        XCTAssertEqual(applied.quality, .performance)
        XCTAssertEqual(applied.memory, .lean)
    }

    func testEveryChoiceHasAReason() {
        let r = MacRecommendation.make(physicalMemory: 24 * gib, gpuCores: 16)
        XCTAssertEqual(r.reasons.count, 5)
        XCTAssertTrue(r.reasons.allSatisfy { !$0.isEmpty })
    }
}
