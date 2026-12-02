import XCTest
@testable import BareMetalLauncher

final class LiftInputsTests: XCTestCase {
    private let registry = ["BAREMETAL_RENDER_SCALE": "unset", "BAREMETAL_LIFT_TSO": "default",
                            "BAREMETAL_LIFT_NEON_HELPERS": "on", "BAREMETAL_NO_HANG_WATCHDOG": "on"]

    func testOnlyLiftTimeSwitchesAreLiftInputs() {
        let run = ["BAREMETAL_OUTPUT": "1664x936", "BAREMETAL_LIFT_TSO": "strict", "BAREMETAL_LIFT_DIR": "/x",
                   "BAREMETAL_STATS_HUD": "1", "BAREMETAL_UPSCALER": "9"]
        XCTAssertEqual(LiftInputs.of(run), ["BAREMETAL_OUTPUT": "1664x936", "BAREMETAL_LIFT_TSO": "strict",
                                            "BAREMETAL_UPSCALER": "9"])
    }

    func testALiftMadeWithNothingMatchesLiftAllDefaultsAndRegistryDefaults() {
        let run = ["BAREMETAL_OUTPUT": "1280x720", "BAREMETAL_UPSCALER": "6", "BAREMETAL_LIFT_TSO": "default",
                   "BAREMETAL_LIFT_NEON_HELPERS": "1", "BAREMETAL_STATS_HUD": "1"]
        XCTAssertEqual(LiftInputs.mismatches(run: run, made: [:], registryDefaults: registry), [])
    }

    func testOtherOutputScaleOrTSONeedAnotherLift() {
        let run = ["BAREMETAL_OUTPUT": "1920x1080", "BAREMETAL_RENDER_SCALE": "1.0", "BAREMETAL_LIFT_TSO": "strict",
                   "BAREMETAL_LIFT_NEON_HELPERS": "0"]
        XCTAssertEqual(LiftInputs.mismatches(run: run, made: [:], registryDefaults: registry), [
            "BAREMETAL_LIFT_NEON_HELPERS", "BAREMETAL_LIFT_TSO", "BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE",
        ])
        XCTAssertEqual(LiftInputs.mismatches(run: run, made: run, registryDefaults: registry), [])
    }

    func testMetalFXUsesAFidelityFXLift() {
        XCTAssertEqual(LiftInputs.mismatches(run: ["BAREMETAL_UPSCALER": "9"], made: ["BAREMETAL_UPSCALER": "7"],
                                             registryDefaults: [:]), [])
        XCTAssertEqual(LiftInputs.mismatches(run: ["BAREMETAL_UPSCALER": "9-check"], made: [:], registryDefaults: [:]),
                       ["BAREMETAL_UPSCALER"])
    }

    func testARecordedLiftIsCheckedAndAnUnrecordedOneIsNot() throws {
        let lift = FileManager.default.temporaryDirectory.appendingPathComponent("bm-lift-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: lift, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: lift) }
        let run = ["BAREMETAL_LIFT_TSO": "strict"]
        XCTAssertNil(LiftInputs.problem(run: run, lift: lift, registryDefaults: registry))
        LiftInputs.record([:], in: lift)
        XCTAssertEqual(LiftInputs.recorded(in: lift), [:])
        let problem = try XCTUnwrap(LiftInputs.problem(run: run, lift: lift, registryDefaults: registry))
        XCTAssertTrue(problem.contains("LIFT_TSO"))
        LiftInputs.record(run, in: lift)
        XCTAssertNil(LiftInputs.problem(run: run, lift: lift, registryDefaults: registry))
    }
}
