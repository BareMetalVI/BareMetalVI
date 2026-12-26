import XCTest
@testable import BareMetalLauncher

final class ChoicesTests: XCTestCase {
    static let m1 = Mac(chip: "Apple M1", gpuCores: 8, memoryGB: 16)
    static let m3 = Mac(chip: "Apple M3", gpuCores: 10, memoryGB: 16)
    static let m4Pro = Mac(chip: "Apple M4 Pro", gpuCores: 20, memoryGB: 24)
    static let m5Pro = Mac(chip: "Apple M5 Pro", gpuCores: 20, memoryGB: 48)

    private func launch(_ preset: Preset, _ mac: Mac, changed: [Choice.ID: String] = [:], hasHardwareRays: Bool = true) -> [String] {
        let wanted = preset.picks(for: mac).merging(changed) { _, new in new }
        let context = ChoiceContext(mac: mac, hasHardwareRays: hasHardwareRays)
        let plan = Choices.launch(Choices.resolve(wanted, context), context)
        return plan.arguments + plan.switches.filter { $0.key != "BAREMETAL_STATS_HUD" }.map { "\($0.key.dropFirst(10))=\($0.value)" }.sorted()
    }

    func testPresetsOnEachKindOfMac() {
        let s = ["--console", "series-s"], x = ["--console", "series-x"], rays = ["--hardware-rays"]
        let medium = ["OUTPUT=1920x1080", "RENDER_SCALE=0.58334"], high = ["OUTPUT=1920x1080", "RENDER_SCALE=0.6667"]
        // Speed keeps the script's option, which has the speed settings too, and takes the rays out of it.
        for mac in [Self.m3, Self.m4Pro, Self.m5Pro] {
            XCTAssertEqual(launch(.speed, mac), rays + s + ["BVH_BUILDER=0", "DISPLAY_SYNC=0", "METAL_RT=0", "OUTPUT=1280x720", "RENDER_SCALE=0.6667"], mac.chip)
        }
        // The script refuses the option on an M1: its plain start, with nothing set.
        XCTAssertEqual(launch(.speed, Self.m1), s)
        XCTAssertEqual(launch(.balanced, Self.m1), s + ["DISPLAY_SYNC=1"] + medium)
        XCTAssertEqual(launch(.balanced, Self.m3), rays + s + medium)
        XCTAssertEqual(launch(.balanced, Self.m4Pro), rays + s + medium)
        XCTAssertEqual(launch(.balanced, Self.m5Pro), rays + x + medium)
        XCTAssertEqual(launch(.quality, Self.m1), s + ["DISPLAY_SYNC=1"] + high)
        // Quality is the script's own --hardware-rays, as tested: nothing is set beside it.
        XCTAssertEqual(launch(.quality, Self.m3), rays + s)
        XCTAssertEqual(launch(.quality, Self.m4Pro), rays + s)
        XCTAssertEqual(launch(.quality, Self.m5Pro), rays + x)
        XCTAssertEqual([Self.m1, Self.m3, Self.m4Pro, Self.m5Pro].map { Preset.recommended(for: $0).preset }, [.speed, .speed, .balanced, .quality])
    }

    func testAChangedChoiceIsAllThatIsSent() {
        XCTAssertEqual(launch(.quality, Self.m5Pro, changed: [.sync: "off"]), ["--hardware-rays", "--console", "series-x", "DISPLAY_SYNC=0"])
        XCTAssertEqual(launch(.quality, Self.m5Pro, changed: [.sound: "muted"]), ["--hardware-rays", "--console", "series-x", "MUTE=1"])
        // Without a switch list that says more, frame generation works with Series S only.
        XCTAssertEqual(launch(.quality, Self.m5Pro, changed: [.frames: "on"]), ["--hardware-rays", "--console", "series-x"])
        XCTAssertEqual(launch(.quality, Self.m5Pro, changed: [.frames: "on", .console: "series-s"]),
                       ["--hardware-rays", "--console", "series-s", "PRESENT_INTERPOLATION=scene"])
    }

    func testWhatAMacOrBuildCannotDoIsLeftOut() {
        XCTAssertEqual(launch(.quality, Self.m3, changed: [.console: "series-x", .sharpness: "2560x1440@0.6667"]).prefix(3),
                       ["--hardware-rays", "--console", "series-s"])
        XCTAssertFalse(launch(.quality, Self.m5Pro, hasHardwareRays: false).contains("--hardware-rays"))
        XCTAssertFalse(launch(.quality, Mac(chip: "Apple M3", gpuCores: 8, memoryGB: 8)).contains("--hardware-rays"))
        let old = ChoiceContext(mac: Self.m5Pro, knownSwitches: ["BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE"], picks: [.console: "series-s"])
        XCTAssertNotNil(Choices.blocked(Choices.table.first { $0.id == .frames }!.options[1], old))
    }

    func testFrameGenerationFollowsTheBuild() {
        let main: Set = ["BAREMETAL_PRESENT_INTERPOLATION", "BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE"]
        let older = main.union(["BAREMETAL_PRESENT_LOWER_EDGE"]), beta = older.union(["BAREMETAL_UPSCALE_TO_OUTPUT"])
        func generates(_ switches: Set<String>, _ console: String) -> Bool {
            let context = ChoiceContext(mac: Self.m5Pro, knownSwitches: switches)
            let plan = Choices.launch(Choices.resolve([.rays: "on", .console: console, .frames: "on"], context), context)
            return plan.switches["BAREMETAL_PRESENT_INTERPOLATION"] == "scene"
        }
        XCTAssertEqual([main, older, beta].map { generates($0, "series-s") }, [false, true, true])
        XCTAssertEqual([main, older, beta].map { generates($0, "series-x") }, [false, false, true])
    }

    @MainActor
    func testMainAndBetaAreTheTwoVersions() {
        let model = AppModel(settings: SettingsStore(persisting: false))
        model.settings.data.worktreeRoot = "/tmp/bmvi-worktrees"
        func build(_ path: String, _ branch: String?, built: Bool = true) -> BuildInfo {
            BuildInfo(path: URL(fileURLWithPath: path), branch: branch, commit: "abc", subject: "", commitDate: nil,
                      arm64Built: built ? Date() : nil, sourceSupportsArm64: true, managed: branch == nil)
        }
        let clone = build("/tmp/clone", "main"), beta = build("/tmp/bmvi-worktrees/branch-beta", nil), pr = build("/tmp/bmvi-worktrees/pr-7", nil)
        model.builds.builds = [clone, pr, build("/tmp/other", "beta"), beta]
        model.use(.beta)
        XCTAssertEqual(model.selectedBuild?.id, beta.id) // the launcher's own checkout comes before a clone on the same branch
        XCTAssertEqual(model.channel, .beta)
        model.use(.main)
        XCTAssertEqual(model.selectedBuild?.id, clone.id)
        model.settings.data.selectedBuild = pr.id
        XCTAssertNil(model.channel)
        model.builds.builds = [build("/tmp/bmvi-worktrees/branch-beta", nil, built: false)]
        XCTAssertNil(model.build(for: .beta))
    }

    func testNoChoiceSetsAMemoryValue() {
        let allowed: Set = ["BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE", "BAREMETAL_PRESENT_INTERPOLATION", "BAREMETAL_DISPLAY_SYNC",
                            "BAREMETAL_MUTE", "BAREMETAL_STATS_HUD", "BAREMETAL_METAL_RT", "BAREMETAL_BVH_BUILDER"]
        XCTAssertEqual(Set(Choices.table.flatMap(\.options).flatMap(\.switches.keys)), allowed)
    }

    func testEachChoiceIsOneLine() {
        for option in Choices.table.flatMap(\.options) { XCTAssertLessThanOrEqual(option.gives.count, 90, option.gives) }
    }

    func testAPresetShowsFpsOnlyOnTheMacTheyCameFrom() {
        XCTAssertNotNil(Preset.quality.measured(on: Self.m5Pro))
        XCTAssertNil(Preset.speed.measured(on: Self.m5Pro))
        for mac in [Self.m1, Self.m3, Self.m4Pro] { for preset in Preset.allCases { XCTAssertNil(preset.measured(on: mac)) } }
    }

    @MainActor
    func testChangingOneChoiceMakesThePresetCustom() {
        let model = AppModel(settings: SettingsStore(persisting: false))
        model.mac = Self.m5Pro
        XCTAssertEqual(model.preset, .quality)
        let sound = Choices.table.first { $0.id == .sound }!, sharpness = Choices.table.first { $0.id == .sharpness }!
        model.pick("muted", for: sound)
        XCTAssertEqual(model.preset, .quality)
        model.pick("1920x1080@0.58334", for: sharpness)
        XCTAssertEqual(model.preset, .custom)
        // The other choices stay as the preset had them.
        XCTAssertEqual(model.launchPlan.arguments, ["--hardware-rays", "--console", "series-x"])
        XCTAssertEqual(model.launchPlan.switches["BAREMETAL_RENDER_SCALE"], "0.58334")
        model.choose(.speed)
        XCTAssertEqual(model.launchPlan.switches["BAREMETAL_METAL_RT"], "0")
        XCTAssertEqual(model.launchPlan.switches["BAREMETAL_MUTE"], "1")
        // The Switches page wins.
        model.settings.setSwitch("BAREMETAL_MUTE", "0")
        XCTAssertEqual(model.launchPlan.switches["BAREMETAL_MUTE"], "0")
    }

    func testSettingsOfOlderLaunchersStillLoad() throws {
        func load(_ json: String) throws -> SettingsData { try JSONDecoder().decode(SettingsData.self, from: Data(json.utf8)) }
        // 0.1.1 with one of its own presets: the preset's switches and the harmful memory setting go.
        let shipped = try load(#"""
            {"presetID":"best-picture","console":"automatic","buildJobs":4,"runtime":"rosetta","pinnedSwitches":["BAREMETAL_FAST_HASH"],
             "quick":{"quality":"performance","rayTracing":true,"warmup":"fast","mute":true,"hud":true,"memory":"lean","windowMode":"fullscreen"},
             "switchValues":{"BAREMETAL_CONSOLE_PIPELINES":"0"},"userPresets":[]}
            """#)
        XCTAssertNil(shipped.preset)
        XCTAssertEqual(shipped.picks, [.sound: "muted", .fps: "on", .window: "fullscreen"])
        XCTAssertEqual(shipped.switchValues, [:])
        XCTAssertEqual(shipped.buildJobs, 4)
        // Switches set by hand, and saved sets, stay.
        let own = try load(#"""
            {"presetID":"custom","console":"series-x","switchValues":{"BAREMETAL_FAST_HASH":"0"},
             "userPresets":[{"id":"A","name":"Mine","symbol":"star.fill","summary":"","order":100,"quick":{},"switches":{"BAREMETAL_LOG":"1"},
                             "showQuickSettings":false,"builtIn":false}]}
            """#)
        XCTAssertEqual(own.switchValues, ["BAREMETAL_FAST_HASH": "0"])
        XCTAssertEqual(own.userPresets, [SwitchSet(id: "A", name: "Mine", switches: ["BAREMETAL_LOG": "1"])])
        // What this launcher saves comes back.
        var data = SettingsData()
        data.preset = .custom
        data.picks = [.rays: "on", .sharpness: "1920x1080@0.6667"]
        data.switchValues = ["BAREMETAL_LOG": "1"]
        let again = try JSONDecoder().decode(SettingsData.self, from: JSONEncoder().encode(data))
        XCTAssertEqual(again.preset, .custom)
        XCTAssertEqual(again.picks, data.picks)
        XCTAssertEqual(again.switchValues, data.switchValues)

        let run = try JSONDecoder().decode(RunRecord.self, from: Data(#"""
            {"id":"6F9619FF-8B86-D011-B42D-00C04FC964FF","buildName":"main","buildPath":"/tmp/main","commit":"abc1234",
             "runtime":"rosetta","preset":"Play","started":0,"shotsPath":"/tmp/shots","switches":{}}
            """#.utf8))
        XCTAssertNil(run.arguments)
    }
}

final class ProgressTests: XCTestCase {
    func testStagesAndTheTwoFrameRates() {
        var progress = RunProgress()
        progress.scriptLine("Lifting the title for the arm64 host into /tmp/lift/a b")
        XCTAssertEqual(progress.firstTranslation?.path, "/tmp/lift/a b")
        progress.scriptLine("Log: runs/x/baremetal.log")
        XCTAssertEqual(progress.stage, .shaders)
        progress.logLine("2026-12-26T10:04:20.909500Z  INFO baremetal::warm: shaders translated before the title containers=19106 cached=19106 cached_refused=0 translated=12 refused=0 damaged=0 secs=1")
        XCTAssertTrue(progress.detail.hasPrefix("12 shaders"))
        progress.logLine("2026-12-26T10:04:22.602407Z  INFO baremetal::warm: compute pipelines made before the title; starting it shaders=1557 made=1540")
        XCTAssertEqual(progress.stage, .title)
        func draws(_ time: String, _ frame: Int, _ recorded: Int) -> String {
            "2026-12-26T\(time)Z  INFO baremetal_gpu::native::glue: native draws so far frame=\(frame) recorded=\(recorded) encoded=1"
        }
        progress.logLine(draws("10:05:00.000000", 64, 640))
        progress.logLine(draws("10:05:02.000000", 128, 1280))
        XCTAssertEqual(progress.stage, .title)
        XCTAssertEqual(progress.realFPS, 32)
        XCTAssertEqual(progress.shownFPS, 32)
        progress.logLine("2026-12-26T10:05:03.0Z  INFO baremetal_metal::present_interp: present interpolation: mode=Scene real=64 real_fps=23.3 shown=63 presented=127 presented_fps=46.4 encodes=64")
        progress.logLine(draws("10:05:06.000000", 192, 200_000))
        XCTAssertEqual(progress.stage, .world)
        XCTAssertEqual(progress.realFPS, 16)
        XCTAssertEqual(progress.shownFPS, 46.4)
    }

    func testInShortStopsAtItsEnd() {
        let rows = RunProgress.inShort("== log\n\n-- in short (times in minutes count from the start)\n  Mac:             Apple M5 Pro, 48 GB\n  picture time:    median 41.2 ms, x: y\n\n-- startup\n  other: 1\n")
        XCTAssertEqual(rows.map(\.name), ["Mac", "frame time"])
        XCTAssertEqual(rows.last?.value, "median 41.2 ms, x: y")
    }

    func testTranslationIsFoundByItsBakedSettings() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let lift = root.appendingPathComponent("0123456789ab-01234567")
        try FileManager.default.createDirectory(at: lift, withIntermediateDirectories: true)
        try "BAREMETAL_OUTPUT=1920x1080\nBAREMETAL_RENDER_SCALE=0.666700006\nBAREMETAL_UPSCALER=6\nBAREMETAL_NO_HANG_WATCHDOG=1\n"
            .write(to: lift.appendingPathComponent(".settings"), atomically: true, encoding: .utf8)
        XCTAssertFalse(LongStart.isTranslated(switches: [:], rays: true, root: root)) // not finished
        try Data().write(to: lift.appendingPathComponent(".inputs"))
        XCTAssertTrue(LongStart.isTranslated(switches: [:], rays: true, root: root))
        XCTAssertFalse(LongStart.isTranslated(switches: [:], rays: false, root: root))
        XCTAssertTrue(LongStart.isTranslated(switches: ["BAREMETAL_OUTPUT": "1920x1080", "BAREMETAL_RENDER_SCALE": "0.6667"], rays: false, root: root))
        XCTAssertFalse(LongStart.isTranslated(switches: ["BAREMETAL_OUTPUT": "1920x1080", "BAREMETAL_RENDER_SCALE": "0.58334"], rays: true, root: root))
    }

    func testStopReachesTheWholeTreeAndNothingElse() {
        XCTAssertEqual(Set(GameRunner.descendants(of: 10, in: "    1     0\n   10     1\n   11    10\n   12    11\n   13     1\n   14    12\n")), [11, 12, 14])
    }
}
