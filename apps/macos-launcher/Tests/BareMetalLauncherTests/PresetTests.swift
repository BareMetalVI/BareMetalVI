import XCTest
@testable import BareMetalLauncher

/// Presets are data in presets/; every switch they name must be a row of the registry (#771).
final class PresetTests: XCTestCase {
    private let repository = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()

    private func registry(_ names: String...) -> [SwitchInfo] {
        names.map { SwitchInfo(name: $0, kind: "bool", defaultValue: "off", rule: "only 1", status: "stable", purpose: "", section: "") }
    }

    func testPresetNamingAnUnknownSwitchIsRejectedWithItsName() throws {
        let preset = LauncherPreset(id: "x", name: "Sharp", symbol: "star", summary: "", quick: QuickSettings(),
                                    switches: ["BAREMETAL_UPSCALER": "9", "BAREMETAL_NO_SUCH_SWITCH": "1"])
        let known = registry("BAREMETAL_UPSCALER")

        XCTAssertEqual(preset.unknownSwitches(in: known), ["BAREMETAL_NO_SUCH_SWITCH"])
        let message = try XCTUnwrap(preset.rejection(in: known))
        XCTAssertTrue(message.contains("Sharp"))
        XCTAssertTrue(message.contains("BAREMETAL_NO_SUCH_SWITCH"))
        XCTAssertFalse(message.contains("BAREMETAL_UPSCALER,"))
    }

    func testSimpleSettingsSwitchesAreCheckedToo() {
        var quick = QuickSettings()
        quick.rayTracing = true
        let preset = LauncherPreset(id: "x", name: "RT", symbol: "star", summary: "", quick: quick, switches: [:])
        XCTAssertEqual(preset.unknownSwitches(in: registry("BAREMETAL_OUTPUT")), ["BAREMETAL_BVH_BUILDER"])
        XCTAssertNil(preset.rejection(in: registry("BAREMETAL_BVH_BUILDER")))
    }

    func testAnUnreadableRegistryChecksNothing() {
        let preset = LauncherPreset(id: "x", name: "P", symbol: "star", summary: "", quick: QuickSettings(),
                                    switches: ["BAREMETAL_ANYTHING": "1"])
        XCTAssertNil(preset.rejection(in: []))
    }

    func testEveryShippedPresetNamesOnlyRegistrySwitches() throws {
        let registry = SwitchCatalog.load(from: repository)
        try XCTSkipIf(registry.isEmpty, "docs/switches.md not found next to the launcher")
        let result = LauncherPreset.shipped(repository: repository)
        XCTAssertEqual(result.problems, [])
        XCTAssertGreaterThanOrEqual(result.presets.count, 6)
    }

    func testPerformancePresetSelectsMetalFXAndSaysItsCaveats() throws {
        let preset = try XCTUnwrap(LauncherPreset.shipped(repository: repository).presets.first { $0.id == "performance" })
        XCTAssertEqual(preset.allSwitches()["BAREMETAL_UPSCALER"], "9")
        XCTAssertEqual(preset.console, .seriesS)
        let warning = try XCTUnwrap(preset.warning)
        XCTAssertTrue(warning.contains("#828"))
        XCTAssertTrue(warning.contains("M1 Max"))
        // Frame interpolation has no caller yet (#877): no preset sets it.
        for shipped in LauncherPreset.shipped(repository: repository).presets {
            XCTAssertNil(shipped.allSwitches()["BAREMETAL_METALFX_FRAME_INTERPOLATION"])
        }
    }

    func testAShippedPresetWithAnUnknownSwitchIsLeftOutOfTheList() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("presets-\(UUID().uuidString)")
        let presets = root.appendingPathComponent("apps/macos-launcher/presets")
        let docs = root.appendingPathComponent("docs")
        try FileManager.default.createDirectory(at: presets, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: docs, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try "## Test (1)\n| `BAREMETAL_MUTE` | bool | off | only 1 | stable | Mute |\n"
            .write(to: docs.appendingPathComponent("switches.md"), atomically: true, encoding: .utf8)
        try #"{"id":"good","name":"Good","switches":{"BAREMETAL_MUTE":"1"}}"#
            .write(to: presets.appendingPathComponent("1.json"), atomically: true, encoding: .utf8)
        try #"{"id":"bad","name":"Bad","switches":{"BAREMETAL_TYPO":"1"}}"#
            .write(to: presets.appendingPathComponent("2.json"), atomically: true, encoding: .utf8)

        let result = LauncherPreset.shipped(repository: root)
        XCTAssertEqual(result.presets.map(\.id), ["good"])
        XCTAssertEqual(result.problems.count, 1)
        XCTAssertTrue(result.problems[0].contains("BAREMETAL_TYPO"))
    }
}
