import XCTest
@testable import BareMetalLauncher

final class QuickTests: XCTestCase {
    func testPlayAndQuickSettingsDefaultTo1080p() throws {
        let shipped = LauncherPreset.shipped(repository: Shell.builtFromRepository)
        let play = try XCTUnwrap(shipped.first { $0.id == "play" })
        let maxFPS = try XCTUnwrap(shipped.first { $0.id == "max-fps" })
        XCTAssertEqual(QuickSettings().switches(for: .rosetta)["BAREMETAL_OUTPUT"], "1920x1080")
        XCTAssertEqual(play.allSwitches(for: .rosetta)["BAREMETAL_OUTPUT"], "1920x1080")
        XCTAssertEqual(maxFPS.allSwitches(for: .rosetta)["BAREMETAL_OUTPUT"], "1280x720")
    }

    func testQualityOutputOptionsPreserveSavedSelections() {
        XCTAssertEqual(QuickSettings.Quality(rawValue: "quality")?.output, "1920x1080")
        XCTAssertEqual(QuickSettings.Quality.quality1440p.output, "2560x1440")
        XCTAssertEqual(QuickSettings.Quality.quality4K.output, "3840x2160")
    }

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
