import XCTest
@testable import BareMetalLauncher

final class QuickTests: XCTestCase {
    func testPerformanceSelectsTheBuiltInUpscalerOnRosetta() {
        var quick = QuickSettings()
        quick.quality = .performance

        XCTAssertEqual(quick.switches(for: .rosetta), [
            "BAREMETAL_OUTPUT": "1280x720",
            "BAREMETAL_RENDER_SCALE": "1.0",
            "BAREMETAL_UPSCALER": "6"
        ])
        XCTAssertNil(quick.switches(for: .arm64)["BAREMETAL_UPSCALER"])

        for quality in QuickSettings.Quality.allCases where quality != .performance {
            quick.quality = quality
            XCTAssertNil(quick.switches(for: .rosetta)["BAREMETAL_UPSCALER"])
        }
    }
}

final class ConsoleModelTests: XCTestCase {
    func testSeriesXAvailabilityUsesPhysicalMemoryAndExactOverride() {
        let gib: UInt64 = 1 << 30
        XCTAssertTrue(ConsoleModel.seriesXUnavailable(physicalMemory: 18 * gib, override: nil))
        XCTAssertTrue(ConsoleModel.seriesXUnavailable(physicalMemory: 18 * gib, override: "true"))
        XCTAssertFalse(ConsoleModel.seriesXUnavailable(physicalMemory: 18 * gib, override: "1"))
        XCTAssertFalse(ConsoleModel.seriesXUnavailable(physicalMemory: 24 * gib, override: nil))
    }

    func testAutomaticProfileAndLaunchArgument() {
        let gib: UInt64 = 1 << 30
        let cases: [(UInt64, Int?, ConsoleModel, String)] = [
            (16, 7, .seriesS, "less than 32 GB"),
            (24, 8, .seriesS, "less than 32 GB"),
            (32, 10, .seriesS, "fewer than 14"),
            (64, 10, .seriesS, "fewer than 14"),
            (24, 14, .seriesS, "less than 32 GB"),
            (32, 14, .seriesX, "14 GPU cores, 32 GB"),
            (48, 20, .seriesX, "20 GPU cores, 48 GB"),
            (36, 30, .seriesX, "30 GPU cores, 36 GB"),
            (64, 38, .seriesX, "38 GPU cores, 64 GB"),
            (128, 40, .seriesX, "40 GPU cores, 128 GB"),
            (64, nil, .seriesS, "core count unknown")
        ]
        for (memory, cores, console, reason) in cases {
            let automatic = ConsoleModel.automaticProfile(physicalMemory: memory * gib, gpuCores: cores)
            XCTAssertEqual(automatic.console, console)
            XCTAssertTrue(automatic.label.contains(console.title))
            XCTAssertTrue(automatic.label.contains(reason))
            for supportsMemoryPolicy in [true, false] {
                for override in [nil, "1"] {
                    let unavailable = ConsoleModel.seriesXUnavailable(physicalMemory: memory * gib, override: override)
                    XCTAssertEqual(ConsoleModel.automatic.launchArgument(automatic: automatic.console,
                        supportsMemoryPolicy: supportsMemoryPolicy, seriesXUnavailable: unavailable), console.rawValue)
                }
            }
        }
    }

    func testManualSeriesXProtectsLegacyBuilds() {
        XCTAssertEqual(ConsoleModel.seriesX.launchArgument(automatic: .seriesS,
            supportsMemoryPolicy: true, seriesXUnavailable: true), "series-x")
        XCTAssertEqual(ConsoleModel.seriesX.launchArgument(automatic: .seriesS,
            supportsMemoryPolicy: false, seriesXUnavailable: true), "series-s")
        XCTAssertEqual(ConsoleModel.seriesX.launchArgument(automatic: .seriesS,
            supportsMemoryPolicy: false, seriesXUnavailable: false), "series-x")
    }
}
