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
        XCTAssertEqual(launch(.quality, Self.m3, changed: [.console: "series-x", .sharpness: "2560x1440@0.75"]).prefix(3),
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

    func testMoreGeneratedFramesNeedABuildThatKnowsThem() {
        let beta: Set = ["BAREMETAL_PRESENT_INTERPOLATION", "BAREMETAL_PRESENT_LOWER_EDGE", "BAREMETAL_UPSCALE_TO_OUTPUT", "BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE"]
        func sent(_ switches: Set<String>, _ frames: String) -> [String?] {
            let context = ChoiceContext(mac: Self.m5Pro, knownSwitches: switches)
            let plan = Choices.launch(Choices.resolve([.rays: "on", .console: "series-x", .frames: frames], context), context)
            return [plan.switches["BAREMETAL_PRESENT_INTERPOLATION"], plan.switches["BAREMETAL_PRESENT_INTERPOLATION_FACTOR"]]
        }
        let next = beta.union(["BAREMETAL_PRESENT_INTERPOLATION_FACTOR"])
        XCTAssertEqual(["off", "on", "3x", "4x"].map { sent(next, $0) }, [[nil, nil], ["scene", nil], ["scene", "3"], ["scene", "4"]])
        // A build that does not know the factor, or whose list could not be read, gets neither.
        XCTAssertEqual(sent(beta, "on"), ["scene", nil])
        XCTAssertEqual(sent(beta, "3x"), [nil, nil])
        XCTAssertEqual(sent([], "4x"), [nil, nil])
    }

    func testLargeSizes() {
        let x = ["--hardware-rays", "--console", "series-x"]
        XCTAssertEqual(launch(.quality, Self.m5Pro, changed: [.sharpness: "2560x1440@0.75"]), x + ["OUTPUT=2560x1440", "RENDER_SCALE=0.75"])
        XCTAssertEqual(launch(.quality, Self.m5Pro, changed: [.sharpness: "3840x2160@0.5"]), x + ["OUTPUT=3840x2160", "RENDER_SCALE=0.5"])
        for size in ["2560x1440@0.75", "3840x2160@0.5"] {
            let option = Choices.table.first { $0.id == .sharpness }!.option(size)
            XCTAssertEqual(option.id, size)
            XCTAssertNotNil(Choices.blocked(option, ChoiceContext(mac: Self.m3)))
            XCTAssertNil(Choices.blocked(option, ChoiceContext(mac: Self.m4Pro)))
        }
    }

    func testTheMacBookSizeNeedsSeriesXAndAVersionThatKnowsIt() {
        func sent(_ mac: Mac, console: String, knows: Bool) -> [String?] {
            let context = ChoiceContext(mac: mac, knowsMacBookSize: knows)
            let plan = Choices.launch(Choices.resolve([.rays: "on", .console: console, .sharpness: "3456x2160@0.5"], context), context)
            return [plan.switches["BAREMETAL_OUTPUT"], plan.switches["BAREMETAL_RENDER_SCALE"]]
        }
        let size = ["3456x2160", "0.5"]
        XCTAssertEqual(sent(Self.m5Pro, console: "series-x", knows: true), size)
        XCTAssertNotEqual(sent(Self.m5Pro, console: "series-x", knows: false), size)
        XCTAssertNotEqual(sent(Self.m5Pro, console: "series-s", knows: true), size)
        XCTAssertNotEqual(sent(Self.m3, console: "series-x", knows: true), size)
    }

    func testNoChoiceSetsAMemoryValue() {
        let allowed: Set = ["BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE", "BAREMETAL_PRESENT_INTERPOLATION", "BAREMETAL_PRESENT_INTERPOLATION_FACTOR", "BAREMETAL_DISPLAY_SYNC",
                            "BAREMETAL_MUTE", "BAREMETAL_STATS_HUD", "BAREMETAL_METAL_RT", "BAREMETAL_BVH_BUILDER", "BAREMETAL_BUTTON_HINTS", "BAREMETAL_FSR4"]
        XCTAssertEqual(Set(Choices.table.flatMap(\.options).flatMap(\.switches.keys)), allowed)
    }

    func testButtonHintsAreSentOnlyToAVersionThatKnowsThem() {
        var context = ChoiceContext(mac: Self.m5Pro, knownSwitches: ["BAREMETAL_MUTE"])
        XCTAssertNil(Choices.launch(Choices.resolve([:], context), context).switches["BAREMETAL_BUTTON_HINTS"])
        context.knownSwitches.insert("BAREMETAL_BUTTON_HINTS")
        XCTAssertEqual(Choices.launch(Choices.resolve([:], context), context).switches["BAREMETAL_BUTTON_HINTS"], "auto")
        XCTAssertEqual(Choices.launch(Choices.resolve([.buttons: "xbox"], context), context).switches["BAREMETAL_BUTTON_HINTS"], "xbox")
    }

    func testFsr4IsLeftToTheProgramOrTurnedOff() {
        var context = ChoiceContext(mac: Self.m5Pro, knownSwitches: ["BAREMETAL_MUTE"])
        func sent(_ pick: String?) -> String? {
            Choices.launch(Choices.resolve(pick.map { [.fsr4: $0] } ?? [:], context), context).switches["BAREMETAL_FSR4"]
        }
        XCTAssertNil(sent("off"), "a version that does not know it")
        context.knownSwitches.insert("BAREMETAL_FSR4")
        XCTAssertEqual([sent(nil), sent("auto"), sent("off")], [nil, nil, "0"])
    }

    func testFsr4FollowsTheProgramsRules() {
        func state(_ switches: [String: String] = [:], rays: Bool = true, chip: String = "Apple M4 Pro", memory: Int = 24, installed: String? = "5.3",
                   gaveUp: Bool = false, macOS: Int = 26) -> Fsr4.State {
            Fsr4.state(arguments: rays ? ["--hardware-rays"] : [], switches: switches,
                       mac: Mac(chip: chip, gpuCores: nil, memoryGB: memory), installed: installed, gaveUp: gaveUp, macOS: macOS)
        }
        XCTAssertEqual(state(), .on)
        XCTAssertEqual(state(["BAREMETAL_METAL_RT": "0", "BAREMETAL_RENDER_SCALE": "0.5"]), .on)
        XCTAssertEqual(state(installed: nil), .missing)
        for other in ["5.4", ""] { XCTAssertEqual(state(installed: other), .otherVersion) }
        XCTAssertEqual(state(gaveUp: true), .gaveUp)
        // Where it cannot run the reason stands alone, and nothing is offered.
        XCTAssertEqual(state(memory: 8, installed: nil), .off("Off by itself on Macs under 16 GB"))
        XCTAssertEqual(state(chip: "Apple M4", memory: 16), .on)
        XCTAssertEqual(state(installed: nil, macOS: 15), .off("Needs macOS 26 or newer"))
        for chip in ["Apple M1", "Apple M2 Max"] { XCTAssertEqual(state(rays: false, chip: chip, installed: nil), .off("Needs an M3 or newer")) }
        for lacking in [state(rays: false, memory: 16, installed: nil), state(["BAREMETAL_UPSCALER": "7"], installed: nil)] {
            XCTAssertTrue(lacking.line.hasPrefix("Needs ray tracing"))
            XCTAssertFalse(lacking.canRun || lacking.offersApp)
        }
        XCTAssertTrue(state(["BAREMETAL_RENDER_SCALE": "1"]).line.hasPrefix("Off by itself at the scale"))
        XCTAssertEqual(state(["BAREMETAL_FSR4": "0"]), .off("Off"))
        XCTAssertEqual(state(["BAREMETAL_FSR4": "/else"], memory: 16, installed: nil), .off("Uses the folder set under Advanced"))
        XCTAssertEqual([.missing, .otherVersion, .gaveUp, .on].map(\Fsr4.State.offersApp), [true, true, false, false])
        XCTAssertEqual([.missing, .otherVersion, .gaveUp, .on].map(\Fsr4.State.canRun), [true, true, true, true])
        XCTAssertTrue(Fsr4.State.otherVersion.line.contains("probably updated"))
    }

    func testLooksForFsr4WhereTheProgramDoes() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("fsr4 \(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let places = ["system", "home"].map { root.appendingPathComponent($0) }
        func install(_ version: String, _ place: URL) throws {
            let contents = place.appendingPathComponent("FSR4Mac.app/Contents")
            try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
            try PropertyListSerialization.data(fromPropertyList: ["CFBundleShortVersionString": version], format: .xml, options: 0)
                .write(to: contents.appendingPathComponent("Info.plist"))
        }
        XCTAssertNil(Fsr4.installed(in: places))
        try install("5.3", places[1])
        XCTAssertEqual(Fsr4.installed(in: places), "5.3")
        // The first one counts, whatever its version.
        try install("5.4", places[0])
        XCTAssertEqual(Fsr4.installed(in: places), "5.4")

        XCTAssertFalse(Fsr4.gaveUp(cache: root))
        try FileManager.default.createDirectory(at: root.appendingPathComponent("fsr4"), withIntermediateDirectories: true)
        for (note, gaveUp) in [(".", false), ("..", true)] {
            try Data(note.utf8).write(to: root.appendingPathComponent("fsr4/unfinished"))
            XCTAssertEqual(Fsr4.gaveUp(cache: root), gaveUp)
        }
    }

    func testAnM4MaxStartsWithRays() {
        let mac = Mac(chip: "Apple M4 Max", gpuCores: 40, memoryGB: 64)
        XCTAssertEqual(Preset.recommended(for: mac).preset, .quality)
        XCTAssertTrue(Choices.hasRays(ChoiceContext(mac: mac)))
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
        // The 1440p of 0.2.1 becomes the tried one, not the first size.
        XCTAssertEqual(try load(#"{"preset":"custom","picks":{"sharpness":"2560x1440@0.6667"}}"#).picks[.sharpness], "2560x1440@0.75")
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
        XCTAssertEqual(progress.translation?.path, "/tmp/lift/a b")
        progress.scriptLine("Log: runs/x/baremetal.log")
        XCTAssertEqual(progress.stage, .shaders)
        progress.logLine("2026-12-26T10:04:20.909500Z  INFO baremetal::warm: shaders translated before the title containers=19106 cached=19106 cached_refused=0 translated=12 refused=0 damaged=0 secs=1")
        XCTAssertTrue(progress.detail.hasPrefix("12 new"))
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

    func testOnShowsGeneratedFramesButCheckDoesNot() {
        func progress(_ interpolation: String) -> RunProgress {
            var run = RunProgress()
            run.logLine("2026-12-26T10:05:00.0Z  INFO native draws so far frame=64 recorded=640")
            run.logLine(interpolation)
            run.logLine("2026-12-26T10:05:08.0Z  INFO native draws so far frame=128 recorded=1280")
            return run
        }

        let on = progress("present interpolation: mode=On real=64 real_fps=8.0 shown=56 presented=120 presented_fps=15.0")
        XCTAssertTrue(on.generates)
        XCTAssertEqual(on.realFPS, 8)
        XCTAssertEqual(on.shownFPS, 15)

        let check = progress("present interpolation: mode=Check real=64 real_fps=8.0 shown=0 presented=64 presented_fps=8.0")
        XCTAssertFalse(check.generates)
        XCTAssertEqual(check.shownFPS, 8)
    }

    func testANewSizeTellsHowMuchItCompiles() {
        var progress = RunProgress()
        progress.scriptLine("Starting from the lift with other settings in /tmp/lift/x")
        progress.scriptLine("Updating the lifted title in /tmp/lift/a b")
        XCTAssertEqual(progress.translation?.path, "/tmp/lift/a b")
        progress.scriptLine("21:04:11 compile 3 of 332 units with 12 jobs")
        XCTAssertEqual(progress.compiling?.parts, 3)
        XCTAssertEqual(progress.detail, "0 of 3 parts done. About a minute in all.")
        progress.scriptLine("21:04:11 compile 332 of 332 units with 12 jobs")
        XCTAssertTrue(progress.detail.contains("40 minutes"))
    }

    func testOnlyNewPartsCountForANewSize() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for name in ["a.c", "b.c", "a.o", "b.o"] { try Data().write(to: folder.appendingPathComponent(name)) }
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -100)], ofItemAtPath: folder.appendingPathComponent("a.o").path)
        XCTAssertEqual(RunProgress.translated(in: folder).done, 2)
        XCTAssertEqual(RunProgress.translated(in: folder, since: Date(timeIntervalSinceNow: -50)).done, 1)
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
        XCTAssertEqual(LongStart.translation(switches: [:], rays: true, root: root, reuses: true), .whole)
        try Data().write(to: lift.appendingPathComponent(".inputs"))
        XCTAssertTrue(LongStart.isTranslated(switches: [:], rays: true, root: root))
        XCTAssertFalse(LongStart.isTranslated(switches: [:], rays: false, root: root))
        // Another size: short with a script that starts from this one, everything with an older script.
        let fourK = ["BAREMETAL_OUTPUT": "3840x2160", "BAREMETAL_RENDER_SCALE": "0.5"]
        XCTAssertNil(LongStart.translation(switches: [:], rays: true, root: root, reuses: true))
        XCTAssertEqual(LongStart.translation(switches: fourK, rays: true, root: root, reuses: true), .size)
        XCTAssertEqual(LongStart.translation(switches: fourK, rays: true, root: root, reuses: false), .whole)
        XCTAssertTrue(LongStart.isTranslated(switches: ["BAREMETAL_OUTPUT": "1920x1080", "BAREMETAL_RENDER_SCALE": "0.6667"], rays: false, root: root))
        XCTAssertFalse(LongStart.isTranslated(switches: ["BAREMETAL_OUTPUT": "1920x1080", "BAREMETAL_RENDER_SCALE": "0.58334"], rays: true, root: root))
    }

    func testStopReachesTheWholeTreeAndNothingElse() {
        XCTAssertEqual(Set(GameRunner.descendants(of: 10, in: "    1     0\n   10     1\n   11    10\n   12    11\n   13     1\n   14    12\n")), [11, 12, 14])
    }
}
