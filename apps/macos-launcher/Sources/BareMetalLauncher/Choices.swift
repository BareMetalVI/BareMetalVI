import Foundation

/// What decides which choices this Mac has.
struct Mac: Equatable {
    /// As macOS names it, for example "Apple M5 Pro".
    var chip: String
    /// nil when it could not be read.
    var gpuCores: Int?
    var memoryGB: Int

    /// A tester's M4 Max stopped with a graphics fault about a minute into the world with ray tracing, and did not
    /// without it (README, known problems). Delete this when it is cured.
    var raysHang: Bool { chip == "Apple M4 Max" }
    /// The number after the M; 0 for a name of another form.
    var generation: Int { chip.firstMatch(of: /^Apple M(\d+)/).flatMap { Int($0.1) } ?? 0 }
    var text: String {
        [chip, gpuCores.map { "\($0) GPU cores" }, "\(memoryGB) GB memory"].compactMap { $0 }.joined(separator: ", ")
    }

    static let current: Mac = {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var name = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("machdep.cpu.brand_string", &name, &size, nil, 0)
        return Mac(chip: String(cString: name), gpuCores: ConsoleModel.appleGPUCores,
                   memoryGB: Int(ProcessInfo.processInfo.physicalMemory >> 30))
    }()
}

/// What an option may depend on: the Mac, the build, and the choices above it in the table.
struct ChoiceContext {
    var mac: Mac
    /// run-native.sh of the build knows `--hardware-rays`.
    var hasHardwareRays = true
    /// BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY=1 is set on the Switches page.
    var allowsSeriesX = false
    /// The switches the build knows; empty when its list could not be read.
    var knownSwitches: Set<String> = []
    /// BAREMETAL_OUTPUT of the build takes 3456x2160.
    var knowsMacBookSize = false
    var picks: [Choice.ID: String] = [:]
}

struct ChoiceOption: Identifiable {
    var id: String
    var title: String
    /// What it brings, then what it costs: one line of at most 90 characters.
    var gives: String
    /// Behind the info button: what more there is to know.
    var more: String?
    /// Beside the option: the frame rate we measured with it, on the Mac named in `Choices.measuredOn`.
    var fps: String?
    /// Behind the info button: measured numbers with the Mac they come from, or "Not measured." where a player expects one.
    var measured: String?
    var switches: [String: String] = [:]
    var arguments: [String] = []
    /// Why it cannot be chosen; nil when it can.
    var blocked: (ChoiceContext) -> String? = { _ in nil }
}

struct Choice: Identifiable {
    enum ID: String, Codable, CodingKeyRepresentable { case rays, console, sharpness, frames, fsr4, sync, window, sound, fps, buttons }
    var id: ID
    var title: String
    var symbol: String
    /// Speed and quality belong to a preset: changing one makes it Custom. Window and sound do not.
    var inPreset = true
    /// The first one is what stays when the chosen one is not possible.
    var options: [ChoiceOption]

    /// Off and on are shown as a switch, everything else as a menu.
    var isToggle: Bool { options.map(\.id) == ["off", "on"] }
    func option(_ id: String?) -> ChoiceOption { options.first { $0.id == id } ?? options[0] }
}

/// The table of all choices. A new setting or a new number is one entry here.
enum Choices {
    static let measuredOn = "Frame rates (fps, frames per second) are from our M5 Pro with 48 GB, in and around a house. Yours will differ, and in the city they are lower."

    static let table: [Choice] = [
        Choice(id: .rays, title: "Hardware ray tracing", symbol: "rays", options: [
            // The script's option also holds the speed settings, so it stays with the rays off. Without
            // BVH_BUILDER=0 the game would trace them in software, which is slower than the hardware.
            ChoiceOption(id: "off", title: "Off", gives: "More fps. Rooms and shade look flatter.",
                         fps: "not measured", measured: "M5 Pro, 48 GB, an earlier version: 9 ms less for each frame indoors, 6 ms less outdoors.",
                         switches: ["BAREMETAL_METAL_RT": "0", "BAREMETAL_BVH_BUILDER": "0"], arguments: ["--hardware-rays"]),
            ChoiceOption(id: "on", title: "On", gives: "Light, shadows and reflections as on the console. Costs fps and memory.",
                         fps: "23 to 26 fps", measured: "M5 Pro, 48 GB, Series X: 23 to 26 fps, about 19 in the city. Up to 25 GB of memory on a drive.",
                         arguments: ["--hardware-rays"],
                         blocked: { context in
                             if !context.hasHardwareRays { return "This build is too old for it. Get a newer one in Settings, Builds." }
                             if context.mac.generation < 3 { return "Needs an M3 or newer: older chips cannot trace rays in hardware." }
                             if context.mac.raysHang { return "For now the graphics chip of an M4 Max can hang with it." }
                             return context.mac.memoryGB < 16 ? "Needs at least 16 GB of memory." : nil
                         }),
        ]),
        Choice(id: .console, title: "Console profile", symbol: "gamecontroller", options: [
            ChoiceOption(id: "series-s", title: "Series S", gives: "Needs less memory. Some things look different from Series X.",
                         more: "The colour of a shirt was wrong in our tests.",
                         fps: "not measured", measured: "M5 Pro, 48 GB: about 1 ms less graphics time for each frame than Series X at the same size.",
                         arguments: ["--console", "series-s"]),
            ChoiceOption(id: "series-x", title: "Series X", gives: "The larger console's world. Needs more memory: 32 GB or more is better.",
                         fps: "23 to 26 fps", measured: "M5 Pro, 48 GB, with ray tracing: up to 25 GB of memory on a drive.",
                         arguments: ["--console", "series-x"],
                         blocked: { $0.mac.memoryGB < 24 && !$0.allowsSeriesX ? "Needs at least 24 GB of memory." : nil }),
        ]),
        Choice(id: .sharpness, title: "Sharpness", symbol: "square.resize", options: [
            size("1280x720", "0.6667", title: "Low: 720p", gives: "Highest fps. Clearly blurred.",
                 more: "The game draws 853 × 480 and enlarges it.", fps: "not measured", measured: "Not measured."),
            size("1920x1080", "0.58334", title: "Medium: 1080p, softer", gives: "A few more fps than High, with a little less detail.",
                 more: "The game draws 1120 × 630 and enlarges it: 9 to 16 % less fine detail than High.",
                 fps: "25 to 28 fps", measured: "M5 Pro, 48 GB, ray tracing, our own test build: 27.9 fps in a house (High: 25.9), 24.9 in a street (High: 24.4)."),
            size("1920x1080", "0.6667", title: "High: 1080p", gives: "Sharp, and the size we test most.",
                 more: "The game draws 1280 × 720 and enlarges it. A few fps fewer than Medium.",
                 fps: "23 to 26 fps", measured: "M5 Pro, 48 GB, Series X, ray tracing: 23 to 26 fps, about 19 in the city."),
            size("2560x1440", "0.75", title: "Very high: 1440p", gives: "Sharper than High, but slower. For large screens and fast Macs.",
                 more: largeSize,
                 fps: "about 20 fps", measured: "M5 Pro, 48 GB, ray tracing: about 20 fps in and around a house, one short try. Expect less in the city.",
                 blocked: { $0.mac.memoryGB < 24 ? "Needs at least 24 GB of memory." : nil }),
            size("3840x2160", "0.5", title: "4K", gives: "The sharpest image, and the slowest. Needs a fast Mac with much memory.",
                 more: "Best with 32 GB of memory or more. " + largeSize,
                 fps: "about 18 fps", measured: "M5 Pro, 48 GB, ray tracing: about 18 fps in and around a house, one short try. Expect less in the city. The graphics chip was at 100 %, and about 20 GB of memory were in use.",
                 blocked: { $0.mac.memoryGB < 24 ? "Needs at least 24 GB of memory." : nil }),
            size("3456x2160", "0.5", title: "MacBook full screen, no black bars", gives: "Nearly as sharp as 4K, in the shape of a MacBook screen. For full screen.",
                 more: "Best with 32 GB of memory or more. The map and the texts come out a little narrower. The game draws 1728 × 1080 and enlarges it.",
                 fps: "not measured", measured: "Not measured.",
                 blocked: { context in
                     if context.mac.memoryGB < 24 { return "Needs at least 24 GB of memory." }
                     // An older version takes the size for a mistake; Series S has no room for it.
                     if !context.knowsMacBookSize { return "This version does not have it yet." }
                     return context.picks[.console] == "series-x" ? nil : "Works only with the Series X profile."
                 }),
        ]),
        Choice(id: .frames, title: "Frame generation", symbol: "square.stack.3d.forward.dottedline", options: [
            ChoiceOption(id: "off", title: "Off", gives: "Every frame you see is a real one.", fps: "23 to 26 fps"),
            ChoiceOption(id: "on", title: "2x", gives: "Smoother to look at. The game is not faster, and controls answer a little later.",
                         more: "It puts a generated frame between two real ones. Controls answer about 30 ms later. While driving, about a third of the generated frames have a fault at the lower edge. Real fps are what the game makes; shown fps count the generated frames too.",
                         fps: "22 to 24 real, 45 to 48 shown", measured: "M5 Pro, 48 GB, Series X, our own test build. House: 24.4 real and 47.9 shown fps (off: 25.5). Street: 22.4 real and 44.7 shown fps (off: 23.2).",
                         switches: ["BAREMETAL_PRESENT_INTERPOLATION": "scene"],
                         // The build's switch list tells what it can do: PRESENT_LOWER_EDGE came with the value `scene`,
                         // UPSCALE_TO_OUTPUT with Series X.
                         blocked: noFrameGeneration),
            manyFrames(3, gives: "Smoother than 2x, with more faults in the image. Controls do not get faster."),
            manyFrames(4, gives: "The smoothest, with the most faults in the image. Controls do not get faster."),
        ]),
        // In no preset: by itself the program decides. Fsr4.line says under it what that comes to on this Mac.
        Choice(id: .fsr4, title: "FSR 4", symbol: "wand.and.rays", inPreset: false, options: [
            ChoiceOption(id: "auto", title: "Automatic", gives: "",
                         more: "FSR 4 enlarges the picture in place of the game's own way. It comes from FSR4Mac 5.3, an app by others that you install yourself in Applications. It is not part of this launcher. The first seconds of a start still use the game's own way, and if anything does not fit, the game goes on with that. It takes about 320 MB of memory. While it is on, the game's settings window cannot open web pages or change the icon. With frame generation it is not tested.",
                         measured: "M5 Pro, 48 GB, 4K, our own test build: about 6 ms of graphics time for each frame."),
            ChoiceOption(id: "off", title: "Off", gives: "The game enlarges the picture in its own way.", switches: ["BAREMETAL_FSR4": "0"]),
        ]),
        Choice(id: .sync, title: "Screen sync", symbol: "display", options: [
            ChoiceOption(id: "off", title: "Off", gives: "Controls answer about 16 ms faster, but frames can be torn.", switches: ["BAREMETAL_DISPLAY_SYNC": "0"]),
            ChoiceOption(id: "on", title: "On", gives: "No torn frames. Controls answer about 16 ms later.", switches: ["BAREMETAL_DISPLAY_SYNC": "1"]),
        ]),
        Choice(id: .window, title: "Window", symbol: "macwindow", inPreset: false, options: [
            ChoiceOption(id: "windowed", title: "Window", gives: ""),
            ChoiceOption(id: "fullscreen", title: "Full screen", gives: ""),
        ]),
        Choice(id: .sound, title: "Sound", symbol: "speaker.wave.2", inPreset: false, options: [
            ChoiceOption(id: "on", title: "On", gives: ""),
            ChoiceOption(id: "muted", title: "Muted", gives: "", switches: ["BAREMETAL_MUTE": "1"]),
        ]),
        Choice(id: .fps, title: "Show fps in the game", symbol: "gauge.with.needle", inPreset: false, options: [
            // Sent when off too: without the switch the runtime takes what was saved in its own panel.
            ChoiceOption(id: "off", title: "Off", gives: "", switches: ["BAREMETAL_STATS_HUD": "0"]),
            ChoiceOption(id: "on", title: "On", gives: "", switches: ["BAREMETAL_STATS_HUD": "1"]),
        ]),
        Choice(id: .buttons, title: "Buttons on screen", symbol: "gamecontroller", inPreset: false, options: [
            ChoiceOption(id: "auto", title: "Follow the device", gives: "The game shows the buttons of what you play with.",
                         switches: ["BAREMETAL_BUTTON_HINTS": "auto"]),
            ChoiceOption(id: "keyboard", title: "Keyboard", gives: "", switches: ["BAREMETAL_BUTTON_HINTS": "keyboard"]),
            ChoiceOption(id: "playstation", title: "PlayStation", gives: "", switches: ["BAREMETAL_BUTTON_HINTS": "playstation"]),
            ChoiceOption(id: "xbox", title: "Xbox", gives: "", switches: ["BAREMETAL_BUTTON_HINTS": "xbox"]),
        ]),
    ]

    private static let largeSize = "The game draws 1920 × 1080 and enlarges it."

    private static func noFrameGeneration(_ context: ChoiceContext) -> String? {
        if !context.knownSwitches.isEmpty, !context.knownSwitches.contains("BAREMETAL_PRESENT_LOWER_EDGE") {
            return "This version does not have it yet. Beta does."
        }
        return context.picks[.console] == "series-x" && !context.knownSwitches.contains("BAREMETAL_UPSCALE_TO_OUTPUT")
            ? "Works only with the Series S profile in this version." : nil
    }

    private static func manyFrames(_ factor: Int, gives: String) -> ChoiceOption {
        ChoiceOption(id: "\(factor)x", title: "\(factor)x", gives: gives,
                     more: "An experiment. \(factor - 1) of every \(factor) frames you see are generated, so real fps stay low while shown fps go up. A screen shows no more frames than its refresh rate.",
                     fps: "not measured", measured: "Not measured.",
                     switches: ["BAREMETAL_PRESENT_INTERPOLATION": "scene", "BAREMETAL_PRESENT_INTERPOLATION_FACTOR": "\(factor)"],
                     // Locked too when the build's list could not be read: without the switch it would be 2x under another name.
                     blocked: { context in
                         noFrameGeneration(context) ?? (context.knownSwitches.contains("BAREMETAL_PRESENT_INTERPOLATION_FACTOR")
                             ? nil : "This version does not have it yet.")
                     })
    }

    private static func size(_ output: String, _ scale: String, title: String, gives: String, more: String? = nil, fps: String? = nil, measured: String? = nil,
                             blocked: @escaping (ChoiceContext) -> String? = { _ in nil }) -> ChoiceOption {
        ChoiceOption(id: "\(output)@\(scale)", title: title, gives: gives, more: more, fps: fps, measured: measured,
                     switches: ["BAREMETAL_OUTPUT": output, "BAREMETAL_RENDER_SCALE": scale], blocked: blocked)
    }

    /// Why this option cannot be chosen now.
    static func blocked(_ option: ChoiceOption, _ context: ChoiceContext) -> String? {
        if let reason = option.blocked(context) { return reason }
        guard !context.knownSwitches.isEmpty else { return nil }
        // The option's value 0 needs no switch: a build without it has nothing to turn off.
        let missing = option.switches.contains { $0.value != "0" && !context.knownSwitches.contains($0.key) }
        return missing ? "This version does not have it yet. Try the newest Beta." : nil
    }

    /// The options a start really uses: `wanted`, with the first one where that is not possible.
    static func resolve(_ wanted: [Choice.ID: String], _ context: ChoiceContext) -> [Choice.ID: String] {
        var context = context
        for choice in table {
            let option = choice.option(wanted[choice.id])
            context.picks[choice.id] = blocked(option, context) == nil ? option.id : choice.options[0].id
        }
        return context.picks
    }

    /// Whether this Mac and build can trace rays in hardware, which is also what `--hardware-rays` asks for.
    static func hasRays(_ context: ChoiceContext) -> Bool { blocked(table[0].options[1], context) == nil }

    /// run-native.sh's options and the switches for resolved picks. What the script sets by itself is
    /// left out, so that its values rule. Memory switches are never among them: the script sets those by the Mac.
    static func launch(_ picks: [Choice.ID: String], _ context: ChoiceContext) -> (arguments: [String], switches: [String: String]) {
        let rays = hasRays(context)
        let options = table.filter { rays || $0.id != .rays }.map { $0.option(picks[$0.id]) }
        var switches = options.reduce(into: [:]) { $0.merge($1.switches) { _, new in new } }
        // Both or none: a lift with the scale left out has another folder than one with the same scale set.
        if switches["BAREMETAL_OUTPUT"] == (rays ? "1920x1080" : "1280x720"), switches["BAREMETAL_RENDER_SCALE"] == "0.6667" {
            switches["BAREMETAL_OUTPUT"] = nil
            switches["BAREMETAL_RENDER_SCALE"] = nil
        }
        if !context.knownSwitches.contains("BAREMETAL_BUTTON_HINTS") { switches["BAREMETAL_BUTTON_HINTS"] = nil }
        if !context.knownSwitches.contains("BAREMETAL_FSR4") { switches["BAREMETAL_FSR4"] = nil }
        if switches["BAREMETAL_DISPLAY_SYNC"] == (rays ? "1" : "0") { switches["BAREMETAL_DISPLAY_SYNC"] = nil }
        return (options.flatMap(\.arguments), switches)
    }
}

enum Preset: String, Codable, CaseIterable, Identifiable {
    case speed, balanced, quality, custom
    var id: String { rawValue }
    var title: String {
        switch self {
        case .speed: "Smooth"
        case .balanced: "Balanced"
        case .quality: "Best Picture"
        case .custom: "My Own"
        }
    }
    var symbol: String {
        switch self {
        case .speed: "hare"
        case .balanced: "scalemass"
        case .quality: "sparkles"
        case .custom: "slider.horizontal.3"
        }
    }
    /// `rays`: this Mac and build can trace them.
    func summary(rays: Bool) -> String {
        switch self {
        case .speed: "The smoothest movement. The picture is softer."
        case .balanced: rays ? "A sharp picture with rich light, and good movement." : "A sharper picture, and good movement."
        case .quality: rays ? "The sharpest picture with rich light. Movement is less smooth." : "The sharpest picture. Movement is less smooth."
        case .custom: "Your own mix from More Options."
        }
    }

    /// What to expect of it on this Mac, in one sentence.
    func onThisMac(_ mac: Mac) -> String {
        if let measured = measured(on: mac) { return "On this Mac: \(measured)." }
        switch self {
        case .speed: return mac.memoryGB < 24 ? "The right one for this Mac. Expect short stops in the city." : "Runs best on this Mac."
        case .balanced where mac.memoryGB >= 24, .quality where mac.memoryGB >= 32 && (mac.gpuCores ?? 0) >= 14:
            return "Should run well on this Mac. We have not tried one like it."
        case .balanced, .quality: return "Heavy for this Mac: expect a jerky picture."
        case .custom: return ""
        }
    }

    /// What we measured on this very kind of Mac, without frame generation; nil when we did not.
    func measured(on mac: Mac) -> String? {
        guard mac.chip == "Apple M5 Pro", mac.gpuCores == 20, mac.memoryGB >= 48 else { return nil }
        switch self {
        case .balanced: return "25 to 28 fps, city not measured"
        case .quality: return "23 to 26 fps, about 19 in the city"
        case .speed, .custom: return nil
        }
    }

    /// What the preset picks on this Mac; `Choices.resolve` takes out what it cannot do. Frame
    /// generation is in none: it costs real pictures a second.
    func picks(for mac: Mac) -> [Choice.ID: String] {
        let console = ConsoleModel.automaticProfile(physicalMemory: UInt64(max(mac.memoryGB, 0)) << 30, gpuCores: mac.gpuCores).rawValue
        switch self {
        case .speed, .custom: return [.rays: "off", .console: "series-s", .sharpness: "1280x720@0.6667", .frames: "off", .sync: "off"]
        case .balanced: return [.rays: "on", .console: console, .sharpness: "1920x1080@0.58334", .frames: "off", .sync: "on"]
        case .quality: return [.rays: "on", .console: mac.memoryGB >= 32 ? "series-x" : "series-s",
                               .sharpness: "1920x1080@0.6667", .frames: "off", .sync: "on"]
        }
    }

    static func recommended(for mac: Mac) -> (preset: Preset, reason: String) {
        if mac.memoryGB < 24 {
            return (.speed, "For Macs with less than 24 GB this is a first test version: expect stutters, pauses, and that the game may quit by itself.")
        }
        if mac.generation < 3 { return (.speed, "This chip cannot trace rays in hardware.") }
        if mac.raysHang { return (.speed, "For now the graphics chip of an M4 Max can hang with ray tracing.") }
        if mac.memoryGB < 32 || (mac.gpuCores ?? 0) < 14 { return (.balanced, "It leaves the graphics chip and the memory more room than Best Picture.") }
        return (.quality, "We test on a Mac like this.")
    }
}
