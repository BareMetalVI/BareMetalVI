import Foundation

/// What `BAREMETAL_FSR4` comes to in the next start, by the program's own rules (crates/baremetal-metal/src/fsr4.rs, `find`).
/// Nothing of the app is opened but its Info.plist.
enum Fsr4 {
    static let version = "5.3"

    /// The version of the first FSR4Mac.app in the two places where the program looks; "" when it names none, nil without the app.
    static func installed(in places: [URL] = [URL(fileURLWithPath: "/Applications"), Shell.home.appendingPathComponent("Applications")]) -> String? {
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

    /// One line for the player, in the order of the program's own questions.
    // shortcut: the version is the one the app names; the program compares every file, and macOS may still refuse the app.
    static func line(arguments: [String], switches: [String: String], mac: Mac, installed: String?, gaveUp: Bool) -> String {
        if let own = switches["BAREMETAL_FSR4"], !own.isEmpty {
            return own == "0" ? "Off" : "Uses the folder set under Advanced"
        }
        // Only --hardware-rays sets the upscaler whose place it takes, also with the rays themselves off.
        guard (switches["BAREMETAL_UPSCALER"] ?? (arguments.contains("--hardware-rays") ? "6" : "")) == "6" else {
            // run-native.sh refuses the option on older chips.
            if mac.generation < 3 { return "Needs an M3 or newer" }
            return "Needs ray tracing, which this Mac or version does not have"
        }
        let scale = Float(switches["BAREMETAL_RENDER_SCALE"] ?? "0.6667") ?? 0
        guard scale >= 0.5, scale < 1 else { return "Off by itself at the scale set under Advanced" }
        guard mac.memoryGB >= 24 else { return "Off by itself on Macs under 24 GB" }
        guard let installed else { return "Install FSR4Mac \(version) to use it" }
        guard installed == version else { return "Works only with FSR4Mac \(version), and another version was found" }
        return gaveUp ? "Off by itself: the last two starts ended while it got ready" : "On: FSR4Mac \(version) found"
    }
}
