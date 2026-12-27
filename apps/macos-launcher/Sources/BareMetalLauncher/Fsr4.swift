import Foundation

/// What `BAREMETAL_FSR4` comes to in the next start, by the program's own rules (crates/baremetal-metal/src/fsr4.rs, `find`).
/// Nothing of the app is opened but its Info.plist.
enum Fsr4 {
    static let version = "5.3"
    /// The page of that version, by its makers. The launcher only opens it: it downloads and installs nothing of theirs.
    static let page = URL(string: "https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/tag/crossover-v5.3")!
    static let places = [URL(fileURLWithPath: "/Applications"), Shell.home.appendingPathComponent("Applications")]

    enum State: Equatable {
        /// It cannot run, or not by itself: why.
        case off(String)
        case missing, otherVersion, gaveUp, on

        /// The player can get the app and then has FSR 4.
        var offersApp: Bool { self == .missing || self == .otherVersion }
        /// This Mac and version can have it.
        var canRun: Bool { if case .off = self { false } else { true } }

        var line: String {
            switch self {
            case .off(let why): why
            case .missing: "Install FSR4Mac \(version) to use it"
            case .otherVersion: "Works only with FSR4Mac \(version). Another version was found: it was probably updated"
            case .gaveUp: "Off by itself: the last two starts ended while it got ready"
            case .on: "On: FSR4Mac \(version) found"
            }
        }
    }

    /// The version of the first FSR4Mac.app in the two places where the program looks; "" when it names none, nil without the app.
    static func installed(in places: [URL]) -> String? {
        places.map { $0.appendingPathComponent("FSR4Mac.app") }.first { FileManager.default.fileExists(atPath: $0.path) }.map { app in
            let info = (try? Data(contentsOf: app.appendingPathComponent("Contents/Info.plist")))
                .flatMap { try? PropertyListSerialization.propertyList(from: $0, format: nil) as? [String: Any] }
            return info?["CFBundleShortVersionString"] as? String ?? ""
        }
    }

    /// Two starts that ended while it got ready: the program leaves it alone from then on.
    static func gaveUp(cache: URL) -> Bool {
        ((try? Data(contentsOf: cache.appendingPathComponent("fsr4/unfinished")))?.count ?? 0) >= 2
    }

    /// In the order of the program's own questions.
    // shortcut: the version is the one the app names; the program compares every file, and macOS may still refuse the app.
    static func state(arguments: [String], switches: [String: String], mac: Mac, installed: String?, gaveUp: Bool,
                      macOS: Int = ProcessInfo.processInfo.operatingSystemVersion.majorVersion) -> State {
        if let own = switches["BAREMETAL_FSR4"], !own.isEmpty {
            return .off(own == "0" ? "Off" : "Uses the folder set under Advanced")
        }
        // Only --hardware-rays sets the upscaler whose place it takes, also with the rays themselves off.
        guard (switches["BAREMETAL_UPSCALER"] ?? (arguments.contains("--hardware-rays") ? "6" : "")) == "6" else {
            // run-native.sh refuses the option on older chips.
            if mac.generation < 3 { return .off("Needs an M3 or newer") }
            return .off("Needs ray tracing, which this Mac or version does not have")
        }
        let scale = Float(switches["BAREMETAL_RENDER_SCALE"] ?? "0.6667") ?? 0
        guard scale >= 0.5, scale < 1 else { return .off("Off by itself at the scale set under Advanced") }
        guard mac.memoryGB >= 24 else { return .off("Off by itself on Macs under 24 GB") }
        // FSR4Mac does not open on an older one.
        guard macOS >= 26 else { return .off("Needs macOS 26 or newer") }
        guard let installed else { return .missing }
        guard installed == version else { return .otherVersion }
        return gaveUp ? .gaveUp : .on
    }
}
