import Foundation

/// What decides which choices this Mac has.
struct Mac: Equatable {
    /// As macOS names it, for example "Apple M5 Pro".
    var chip: String
    /// nil when it could not be read.
    var gpuCores: Int?
    var memoryGB: Int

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
    var picks: [Choice.ID: String] = [:]
}

struct ChoiceOption: Identifiable {
    var id: String
    var title: String
    /// What it brings, then what it costs: one line of at most 90 characters.
    var gives: String
    /// Behind the info button: what more there is to know.
    var more: String?
    /// Behind the info button: measured numbers with the Mac they come from, or "Not measured." where a player expects one.
    var measured: String?
    var switches: [String: String] = [:]
    var arguments: [String] = []
    /// Why it cannot be chosen; nil when it can.
    var blocked: (ChoiceContext) -> String? = { _ in nil }
}

struct Choice: Identifiable {
    enum ID: String, Codable, CodingKeyRepresentable { case rays, console, sharpness, frames, sync, window, sound, fps }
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
    static let table: [Choice] = [
        Choice(id: .rays, title: "Hardware ray tracing", symbol: "rays", options: [
            // The script's option also holds the speed settings, so it stays with the rays off. Without
            // BVH_BUILDER=0 the game would trace them in software, which is slower than the hardware.
            ChoiceOption(id: "off", title: "Off", gives: "More fps. Rooms and shade look flatter.",
                         measured: "M5 Pro, 48 GB, an earlier version: 9 ms less for each frame indoors, 6 ms less outdoors.",
                         switches: ["BAREMETAL_METAL_RT": "0", "BAREMETAL_BVH_BUILDER": "0"], arguments: ["--hardware-rays"]),
            ChoiceOption(id: "on", title: "On", gives: "Light, shadows and reflections as on the console. Costs fps and memory.",
                         measured: "M5 Pro, 48 GB, Series X: 23 to 26 fps, about 19 in the city. Up to 25 GB of memory on a drive.",
                         arguments: ["--hardware-rays"],
                         blocked: { context in
                             if !context.hasHardwareRays { return "This build is too old for it. Get a newer one in Settings, Builds." }
                             if context.mac.generation < 3 { return "Needs an M3 or newer: older chips cannot trace rays in hardware." }
                             return context.mac.memoryGB < 16 ? "Needs at least 16 GB of memory." : nil
                         }),
        ]),
        Choice(id: .console, title: "Console profile", symbol: "gamecontroller", options: [
            ChoiceOption(id: "series-s", title: "Series S", gives: "Needs less memory. Some things look different from Series X.",
                         more: "The colour of a shirt was wrong in our tests.",
                         measured: "M5 Pro, 48 GB: about 1 ms less graphics time for each frame than Series X at the same size.",
                         arguments: ["--console", "series-s"]),
            ChoiceOption(id: "series-x", title: "Series X", gives: "The larger console's world. Needs more memory: 32 GB or more is better.",
                         measured: "M5 Pro, 48 GB, with ray tracing: up to 25 GB of memory on a drive.",
                         arguments: ["--console", "series-x"],
                         blocked: { $0.mac.memoryGB < 24 && !$0.allowsSeriesX ? "Needs at least 24 GB of memory." : nil }),
        ]),
        Choice(id: .sharpness, title: "Sharpness", symbol: "square.resize", options: [
            size("1280x720", "0.6667", title: "Low: 853 × 480, shown at 720p", gives: "Highest fps. Clearly blurred.", measured: "Not measured."),
            size("1920x1080", "0.58334", title: "Medium: 1120 × 630, shown at 1080p", gives: "A few more fps than High, with 9 to 16 % less fine detail.",
                 measured: "M5 Pro, 48 GB, ray tracing, our own test build: 27.9 fps in a house (High: 25.9), 24.9 in a street (High: 24.4)."),
            size("1920x1080", "0.6667", title: "High: 1280 × 720, shown at 1080p", gives: "The sharpest tested size. A few fps fewer than Medium.",
                 measured: "M5 Pro, 48 GB, Series X, ray tracing: 23 to 26 fps, about 19 in the city."),
            size("2560x1440", "0.6667", title: "Highest: 1707 × 960, shown at 1440p", gives: "Sharper on a large screen, with fewer fps. We have not tried this size.",
                 measured: "Not measured.",
                 blocked: { $0.mac.memoryGB < 24 ? "Needs at least 24 GB of memory." : nil }),
        ]),
        Choice(id: .frames, title: "Frame generation", symbol: "square.stack.3d.forward.dottedline", options: [
            ChoiceOption(id: "off", title: "Off", gives: "Every frame you see is a real one."),
            ChoiceOption(id: "on", title: "On", gives: "About twice the frames on screen. The game is not faster, and controls lag 30 ms more.",
                         more: "It puts a generated frame between two real ones, so motion looks smoother. While driving, about a third of the generated frames have a fault at the lower edge.",
                         measured: "M5 Pro, 48 GB, Series X, our own test build. House: 24.4 real and 47.9 shown fps (off: 25.5). Street: 22.4 real and 44.7 shown fps (off: 23.2).",
                         switches: ["BAREMETAL_PRESENT_INTERPOLATION": "scene"],
                         // The build's switch list tells what it can do: PRESENT_LOWER_EDGE came with the value `scene`,
                         // UPSCALE_TO_OUTPUT with Series X.
                         blocked: { context in
                             if !context.knownSwitches.isEmpty, !context.knownSwitches.contains("BAREMETAL_PRESENT_LOWER_EDGE") {
                                 return "This version does not have it yet. Beta does."
                             }
                             return context.picks[.console] == "series-x" && !context.knownSwitches.contains("BAREMETAL_UPSCALE_TO_OUTPUT")
                                 ? "Works only with the Series S profile in this version." : nil
                         }),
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
    ]

    private static func size(_ output: String, _ scale: String, title: String, gives: String, measured: String? = nil,
                             blocked: @escaping (ChoiceContext) -> String? = { _ in nil }) -> ChoiceOption {
        ChoiceOption(id: "\(output)@\(scale)", title: title, gives: gives, measured: measured,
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
        if switches["BAREMETAL_DISPLAY_SYNC"] == (rays ? "1" : "0") { switches["BAREMETAL_DISPLAY_SYNC"] = nil }
        return (options.flatMap(\.arguments), switches)
    }
}

enum Preset: String, Codable, CaseIterable, Identifiable {
    case speed, balanced, quality, custom
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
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
        case .speed: rays ? "Highest frame rate. Softer image, no ray tracing." : "Highest frame rate. Softer image."
        case .balanced: rays ? "Ray tracing and more fps than Quality. Slightly softer image." : "Sharper image than Speed. Lower frame rate."
        case .quality: rays ? "Ray tracing and the sharpest image. Lowest frame rate." : "Sharpest image. Lowest frame rate."
        case .custom: "Your own mix of the choices below."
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
        if mac.memoryGB < 32 || (mac.gpuCores ?? 0) < 14 { return (.balanced, "It leaves the graphics chip and the memory more room than Quality.") }
        return (.quality, "We test on a Mac like this.")
    }
}
