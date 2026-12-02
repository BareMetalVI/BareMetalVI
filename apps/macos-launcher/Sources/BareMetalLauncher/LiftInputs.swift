import Foundation

/// The switches a lift is made with (#952). tools/macos/lift-all.sh reads the `BAREMETAL_LIFT_*`
/// ones, and examples/lift_input patches the title's code for the others before it is lifted.
/// A run setting them cannot change the lifted code; only a lift made with them can.
enum LiftInputs {
    /// The patches examples/lift_input makes (loader resolution.rs, the hang watchdog).
    static let patched: Set<String> = [
        "BAREMETAL_OUTPUT", "BAREMETAL_RENDER_SCALE", "BAREMETAL_UPSCALER", "BAREMETAL_NO_HANG_WATCHDOG",
    ]
    /// What lift-all.sh sets when it is not given them.
    static let liftAllDefaults = ["BAREMETAL_OUTPUT": "1280x720", "BAREMETAL_UPSCALER": "6"]
    /// The file in a lift folder that says what the launcher made it with.
    static let recordFile = ".launcher-lift-inputs.json"

    static func isLiftInput(_ name: String) -> Bool {
        patched.contains(name) || (name.hasPrefix("BAREMETAL_LIFT_") && name != "BAREMETAL_LIFT_DIR")
    }

    /// The lift inputs among a run's switches.
    static func of(_ switches: [String: String]) -> [String: String] {
        switches.filter { isLiftInput($0.key) }
    }

    /// One form for values that lift the same: upscaler 9 and 9-check lift as 7 (MetalFX runs
    /// after FidelityFX); on/off words as 1/0.
    static func normalized(_ name: String, _ value: String) -> String {
        let v = value.trimmingCharacters(in: .whitespaces).lowercased()
        if name == "BAREMETAL_UPSCALER" { return ["9", "9-check"].contains(v) ? "7" : v }
        switch v {
        case "on", "true", "yes": return "1"
        case "off", "false", "no": return "0"
        default: return v
        }
    }

    /// The names a run sets differently from what its lift was made with, sorted. `made` is the
    /// lift's record; a name it lacks was made with lift-all.sh's default or else the registry's.
    static func mismatches(run: [String: String], made: [String: String], registryDefaults: [String: String]) -> [String] {
        of(run).compactMap { name, value in
            let lifted = made[name] ?? liftAllDefaults[name] ?? registryDefaults[name]
            guard let lifted, lifted != "unset" else { return name }
            return normalized(name, value) == normalized(name, lifted) ? nil : name
        }.sorted()
    }

    static func record(_ inputs: [String: String], in lift: URL) {
        guard let data = try? JSONEncoder().encode(inputs) else { return }
        try? data.write(to: lift.appendingPathComponent(recordFile), options: .atomic)
    }

    /// What the launcher made this lift with, or nil for a lift it did not record (made before
    /// #952, or by hand): those are not checked.
    static func recorded(in lift: URL) -> [String: String]? {
        guard let data = try? Data(contentsOf: lift.appendingPathComponent(recordFile)) else { return nil }
        return try? JSONDecoder().decode([String: String].self, from: data)
    }

    /// Why a run cannot use this lift, or nil when it can (or the lift has no record).
    static func problem(run: [String: String], lift: URL, registryDefaults: [String: String]) -> String? {
        guard let made = recorded(in: lift) else { return nil }
        let names = mismatches(run: run, made: made, registryDefaults: registryDefaults)
        guard !names.isEmpty else { return nil }
        let list = names.map { $0.replacingOccurrences(of: "BAREMETAL_", with: "") }.joined(separator: ", ")
        return "The lifted title was made with other settings for \(list): build this checkout again to lift it for them."
    }
}
