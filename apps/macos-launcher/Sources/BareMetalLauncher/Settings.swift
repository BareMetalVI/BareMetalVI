import Foundation
import IOKit
import Metal
import Observation

enum ConsoleModel: String {
    case seriesS = "series-s", seriesX = "series-x"
    static let lowMemoryOverride = "BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY"

    // Read the same accelerator property as the runtime. An unknown count selects Series S.
    static let appleGPUCores: Int? = {
        guard let device = MTLCreateSystemDefaultDevice(),
              device.name.hasPrefix("Apple "), device.registryID != 0 else { return nil }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(device.registryID))
        guard service != IO_OBJECT_NULL else { return nil }
        defer { IOObjectRelease(service) }
        guard let count = IORegistryEntryCreateCFProperty(service, "gpu-core-count" as CFString,
                                                          kCFAllocatorDefault, 0)?.takeRetainedValue() as? NSNumber,
              count.intValue > 0 else { return nil }
        return count.intValue
    }()

    /// The profile that fits the Mac: the runtime's own rule, passed on so that older builds follow it too.
    static func automaticProfile(physicalMemory: UInt64, gpuCores: Int?) -> Self {
        physicalMemory >= 32 * (1 << 30) && (gpuCores ?? 0) >= 14 ? .seriesX : .seriesS
    }
}

enum BackdropStyle: String, Codable, CaseIterable, Identifiable {
    case gradient = "gradient"
    case custom = "custom"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .gradient: "Theme gradient"
        case .custom: "Custom picture"
        }
    }
}

/// What the tester chose; saved as JSON in the launcher's folder.
struct SettingsData: Codable {
    var gameFolder: String?
    /// The guided setup: nil never begun, false begun, true done or left.
    var setupFinished: Bool?
    var repository: String?
    var worktreeRoot: String?
    var selectedBuild: String?
    var protectGameFolder = true
    var captureWindow = false
    var captureEvery = 15
    var buildJobs = 6
    var dataDirectory: String?
    var saveProfiles: [SaveProfile] = []
    var selectedSaveID: UUID?
    var cacheDirectory: String?
    /// nil until the player chooses one: then the one recommended for the Mac is used.
    var preset: Preset?
    /// The player's own picks: all of them with Custom, else only window, sound and fps.
    var picks: [Choice.ID: String] = [:]
    /// Switches set on the Switches page; they win over the choices.
    var switchValues: [String: String] = [:]
    /// Saved sets of such switches. The key is the one of older launchers, whose own presets still load.
    var userPresets: [SwitchSet] = []
    /// "neonSunset" (the default), "oceanDrive" or "midnightChrome".
    var theme = "neonSunset"
    /// Home backdrop source: theme gradient or custom picture. Never a picture of the game.
    var backgroundStyle: BackdropStyle = .gradient
    /// A custom picture of the tester's choosing when `backgroundStyle == .custom`.
    var backgroundImage: String?

    init() {}

    private enum LegacyKeys: String, CodingKey { case saveDirectory, presetID, quick }
    private struct LegacyQuick: Decodable { var mute: Bool?; var hud: Bool?; var windowMode: String? }

    // Settings files from older launcher builds lack the newer keys: take the defaults for them.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let old = try decoder.container(keyedBy: LegacyKeys.self)
        let d = SettingsData()
        gameFolder = try c.decodeIfPresent(String.self, forKey: .gameFolder)
        setupFinished = try c.decodeIfPresent(Bool.self, forKey: .setupFinished)
        repository = try c.decodeIfPresent(String.self, forKey: .repository)
        worktreeRoot = try c.decodeIfPresent(String.self, forKey: .worktreeRoot)
        selectedBuild = try c.decodeIfPresent(String.self, forKey: .selectedBuild)
        protectGameFolder = try c.decodeIfPresent(Bool.self, forKey: .protectGameFolder) ?? d.protectGameFolder
        captureWindow = try c.decodeIfPresent(Bool.self, forKey: .captureWindow) ?? d.captureWindow
        captureEvery = try c.decodeIfPresent(Int.self, forKey: .captureEvery) ?? d.captureEvery
        buildJobs = try c.decodeIfPresent(Int.self, forKey: .buildJobs) ?? d.buildJobs
        dataDirectory = try c.decodeIfPresent(String.self, forKey: .dataDirectory)
        saveProfiles = try c.decodeIfPresent([SaveProfile].self, forKey: .saveProfiles) ?? []
        selectedSaveID = try c.decodeIfPresent(UUID.self, forKey: .selectedSaveID)
        if !c.contains(.saveProfiles),
           let path = try old.decodeIfPresent(String.self, forKey: .saveDirectory), !path.isEmpty {
            let folder = URL(fileURLWithPath: path, isDirectory: true)
            let profile = SaveProfile(name: folder.lastPathComponent, path: path)
            saveProfiles = [profile]
            selectedSaveID = profile.id
        }
        cacheDirectory = try c.decodeIfPresent(String.self, forKey: .cacheDirectory)
        preset = (try? c.decodeIfPresent(Preset.self, forKey: .preset)) ?? nil
        picks = (try? c.decodeIfPresent([Choice.ID: String].self, forKey: .picks)) ?? [:]
        // Launchers up to 0.2.1 had 1440p with a smaller inner size.
        if picks[.sharpness] == "2560x1440@0.6667" { picks[.sharpness] = "2560x1440@0.75" }
        switchValues = try c.decodeIfPresent([String: String].self, forKey: .switchValues) ?? [:]
        userPresets = (try? c.decodeIfPresent([SwitchSet].self, forKey: .userPresets)) ?? []
        // Launchers up to 0.1.1. Their quality, ray tracing and memory settings are out of date and stay behind.
        if let presetID = try? old.decodeIfPresent(String.self, forKey: .presetID) {
            // The switches of a preset that came with the launcher go; the ones set by hand stay.
            if presetID != "custom", !userPresets.contains(where: { $0.id == presetID }) { switchValues = [:] }
            let quick = (try? old.decodeIfPresent(LegacyQuick.self, forKey: .quick)) ?? nil
            if quick?.mute == true { picks[.sound] = "muted" }
            if quick?.hud == true { picks[.fps] = "on" }
            if quick?.windowMode == "fullscreen" { picks[.window] = "fullscreen" }
        }
        theme = try c.decodeIfPresent(String.self, forKey: .theme) ?? d.theme
        backgroundImage = try c.decodeIfPresent(String.self, forKey: .backgroundImage)
        if let decodedStyle = try? c.decodeIfPresent(BackdropStyle.self, forKey: .backgroundStyle) {
            backgroundStyle = decodedStyle
        } else {
            backgroundStyle = backgroundImage != nil ? .custom : d.backgroundStyle
        }
    }
}

/// Switches saved under a name on the Switches page.
struct SwitchSet: Codable, Identifiable, Hashable {
    var id = UUID().uuidString
    var name: String
    var switches: [String: String]
}

/// One finished or running game session, kept for the Runs page.
struct RunRecord: Codable, Identifiable, Hashable {
    var id: UUID = UUID()
    var buildName: String
    var buildPath: String
    var commit: String
    var preset: String
    var started: Date
    var ended: Date?
    var exitCode: Int32?
    /// The launcher's Stop ended the run (run-native.sh then exits 130).
    var stopped: Bool?
    var logPath: String?
    var shotsPath: String
    var switches: [String: String]
    /// Options of run-native.sh, such as --hardware-rays; nil in runs of older launchers.
    var arguments: [String]?
    /// The world came on the screen: the next start with these settings is not a first one.
    var reachedWorld: Bool?

    var endedWell: Bool { exitCode == 0 || (stopped == true && exitCode == 130) }
}

@MainActor @Observable
final class SettingsStore {
    var data: SettingsData { didSet { if persisting { save() } } }
    var history: [RunRecord] { didSet { if persisting { saveHistory() } } }

    private let persisting: Bool
    private let file = Shell.supportDirectory.appendingPathComponent("settings.json")
    private let historyFile = Shell.supportDirectory.appendingPathComponent("runs.json")

    init(persisting: Bool = true) {
        self.persisting = persisting
        if !persisting {
            data = SettingsData()
            history = []
            return
        }
        var loaded = (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode(SettingsData.self, from: $0) } ?? SettingsData()
        if loaded.gameFolder == nil,
           let saved = try? String(contentsOf: Shell.runtimeSettingsDirectory.appendingPathComponent("GamePath"), encoding: .utf8) {
            // run-native.sh remembers the last game path (a folder or the .exe); start from it.
            // No file access here: a folder in Downloads would block the launch on macOS's prompt.
            let path = saved.trimmingCharacters(in: .whitespacesAndNewlines)
            if path.hasPrefix("/") {
                loaded.gameFolder = path.lowercased().hasSuffix(".exe") ? (path as NSString).deletingLastPathComponent : path
            }
        }
        data = loaded
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        history = (try? Data(contentsOf: historyFile)).flatMap { try? decoder.decode([RunRecord].self, from: $0) } ?? []
    }

    var repository: URL {
        data.repository.map { URL(fileURLWithPath: $0) }
            ?? Shell.builtFromRepository ?? Shell.ownRepository
    }
    var worktreeRoot: URL {
        data.worktreeRoot.map { URL(fileURLWithPath: $0) } ?? Shell.supportDirectory.appendingPathComponent("worktrees")
    }
    var gameFolder: URL? { data.gameFolder.map { URL(fileURLWithPath: $0) } }
    var cacheDirectory: URL { data.cacheDirectory.map { URL(fileURLWithPath: $0) } ?? Shell.defaultCacheDirectory }
    var dataDirectory: URL { data.dataDirectory.map { URL(fileURLWithPath: $0) } ?? Shell.defaultDataDirectory }
    var selectedSaveProfile: SaveProfile? { data.saveProfiles.first { $0.id == data.selectedSaveID } }

    func saveSwitches(named name: String) {
        data.userPresets.append(SwitchSet(name: name, switches: data.switchValues))
    }

    func setSwitch(_ name: String, _ value: String?) {
        data.switchValues[name] = value
    }

    private func save() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? encoder.encode(data).write(to: file, options: .atomic)
    }

    private func saveHistory() {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted]
        try? encoder.encode(Array(history.prefix(200))).write(to: historyFile, options: .atomic)
    }
}
