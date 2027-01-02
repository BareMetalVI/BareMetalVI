import Foundation

/// The next start does work that is done once: said before it begins.
struct LongStart: Equatable {
    /// The title's code has to be translated for the chosen size.
    var translate: Bool
    /// This version has not reached the world with these settings yet: its shaders are made.
    var shaders: Bool

    /// Only what the size changes is translated: the rest comes from the translation for another size.
    var small = false

    var title: String { small && !shaders ? "This start takes a minute longer" : "The first start takes a while" }
    /// Below Play, before it is pressed; nil when the button itself says it.
    var summary: String? {
        if translate, !small { return nil }
        return shaders ? "The first time, it takes 10 minutes or more until the game appears." : "This picture size is new. The next start takes about a minute longer, once."
    }
    var translateText: String {
        small ? "About a minute, because only a small part changes with the size. No window yet."
            : "About 40 minutes, once for each version of the game. No window yet; you can go on using the Mac."
    }

    enum Translation {
        /// All of it, or only what the size changes in the translation that is there.
        case whole, size
    }

    /// `reuses`: the build's script starts from the translation for another size.
    static func translation(switches: [String: String], rays: Bool, root: URL, reuses: Bool) -> Translation? {
        if isTranslated(switches: switches, rays: rays, root: root) { return nil }
        return reuses && finished(in: root).isEmpty == false ? .size : .whole
    }

    /// The folders of finished translations.
    /// shortcut: any copy of the title counts; two different copies on one Mac would need the hash of the executable.
    private static func finished(in root: URL) -> [URL] {
        let folders = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        // A folder named after a checkout is from an older launcher; the script starts from it, but translates again.
        return folders.filter {
            $0.lastPathComponent.firstMatch(of: /^[0-9a-f]{12}-[0-9a-f]{8}$/) != nil
                && FileManager.default.fileExists(atPath: $0.appendingPathComponent(".inputs").path)
        }
    }

    /// Whether run-native.sh has a finished translation for these switches: it writes the baked
    /// settings into `.settings` (native-binary.sh, lift_settings).
    static func isTranslated(switches: [String: String], rays: Bool, root: URL) -> Bool {
        let output = switches["BAREMETAL_OUTPUT"] ?? (rays ? "1920x1080" : "1280x720")
        let scale = Float(switches["BAREMETAL_RENDER_SCALE"] ?? (rays ? "0.6667" : ""))
        let upscaler = switches["BAREMETAL_UPSCALER"] ?? "6"
        return finished(in: root).contains { folder in
            guard let text = try? String(contentsOf: folder.appendingPathComponent(".settings"), encoding: .utf8) else { return false }
            let baked = Dictionary(text.split(separator: "\n").map { line -> (String, String) in
                let parts = line.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
                return (String(parts[0]), parts.count > 1 ? String(parts[1]) : "")
            }, uniquingKeysWith: { _, last in last })
            return baked["BAREMETAL_OUTPUT"] == output && Float(baked["BAREMETAL_RENDER_SCALE"] ?? "") == scale
                && baked["BAREMETAL_UPSCALER"] == upscaler
        }
    }
}

/// How far a start is and how fast it runs, as far as run-native.sh's output and the log tell.
struct RunProgress {
    enum Stage: Int, CaseIterable, Comparable {
        case translate, shaders, title, world
        static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }
        var title: String {
            switch self {
            case .translate: "Preparing the game"
            case .shaders: "Preparing the graphics"
            case .title: "The game is starting"
            case .world: "You are in the game"
            }
        }
    }

    var stage = Stage.translate
    /// How much of the preparation is done, 0 to 1; nil when it is not known.
    var fraction: Double?
    /// What the current step says about itself.
    var detail = ""
    /// The folder of the translation under way: its files tell how far it is.
    var translation: URL?
    /// How many parts it compiles and since when, as soon as lift-all.sh says so.
    var compiling: (parts: Int, since: Date)?
    /// What the player is told about its length.
    var translationLength = ""
    var frame = 0
    /// Pictures the title makes.
    var realFPS: Double?
    /// Pictures on the screen, with the made ones of frame generation.
    var shownFPS: Double?
    var generates = false
    var samples: [FPSSample] = []

    private var last: (time: Double, frame: Int, draws: Int)?
    private var firstTime: Double?

    mutating func scriptLine(_ line: String) {
        if let folder = line.firstMatch(of: /^Lifting the title for the arm64 host into (.+)$/) {
            translation = URL(fileURLWithPath: String(folder.1), isDirectory: true)
            translationLength = "About 40 minutes in all. You can use the Mac meanwhile."
            detail = translationLength
        } else if let folder = line.firstMatch(of: /^Updating the lifted title in (.+)$/) {
            translation = URL(fileURLWithPath: String(folder.1), isDirectory: true)
            detail = "Only what changed is prepared again."
        } else if let parts = line.firstMatch(of: /^\d\d:\d\d:\d\d compile (\d+) of (\d+) units/), let new = Int(parts.1), let all = Int(parts.2), new > 0 {
            compiling = (new, Date())
            // A new compiler, or a translation that was stopped, can leave much more to do than a new size.
            translationLength = new * 10 > all ? "Up to 40 minutes in all. You can use the Mac meanwhile." : "About a minute in all."
            detail = "0 of \(new) parts done. \(translationLength)"
        } else if line.hasPrefix("Log: ") {
            stage = .shaders
            fraction = nil
            detail = "This can take 10 minutes or more the first time."
            translation = nil
        }
    }

    mutating func logLine(_ line: String) {
        if line.contains("shaders translated before the title") {
            let new = Self.number("translated", in: line) ?? 0
            detail = "\(Int(new)) new graphics parts made. Now they are prepared for your Mac."
        } else if line.contains("compute pipelines made before the title") {
            stage = max(stage, .title)
            detail = "A dark window is normal here."
        } else if line.contains("shaders prewarmed"), stage < .world, let pending = Self.number("pending", in: line) {
            detail = pending > 0 ? "\(Int(pending)) graphics parts still to prepare. A dark window is normal here." : "A dark window is normal here."
        } else if line.contains("present interpolation: mode=Scene ") || line.contains("present interpolation: mode=On ") {
            generates = true
            shownFPS = Self.number("presented_fps", in: line)
        } else if line.contains("native draws so far") {
            pictures(line)
        }
    }

    /// One or two friendly sentences from the rows of `inShort`.
    static func story(_ rows: [(name: String, value: String)], started: Bool, well: Bool) -> String {
        func row(_ name: String) -> String { rows.first { $0.name.hasPrefix(name) }?.value ?? "" }
        guard started else { return well ? "You stopped before the game had started." : "The game did not start." }
        var text = "The game was closed before you were in the world."
        if let match = row("in the world").firstMatch(of: /^([\d.]+) min.*, (\d+) real/), let minutes = Double(match.1), let frames = Double(match.2), minutes > 0 {
            let length = minutes < 1.5 ? "about a minute" : "\(Int(minutes.rounded())) minutes"
            text = "You played for \(length), at about \(Int((frames / minutes / 60).rounded())) fps (frames per second)."
        }
        if !well { return text + " Then the game closed by itself." }
        // Without the rows nothing is known, and nothing is claimed.
        guard !rows.isEmpty else { return "The game is over." }
        if let match = row("stood still").firstMatch(of: /^(\d+)/), let times = Int(match.1), times > 0 {
            text += times == 1 ? " It stood still once for longer than a second." : " It stood still \(times) times for longer than a second."
        } else if row("GPU errors") == "none" { text += " There was no trouble." }
        return text
    }

    /// "native draws so far frame=N recorded=N" comes every 64 real pictures.
    private mutating func pictures(_ line: String) {
        guard let value = Self.number("frame", in: line), let time = Self.seconds(line) else { return }
        let draws = Int(Self.number("recorded", in: line) ?? 0)
        stage = max(stage, .title)
        frame = Int(value)
        if firstTime == nil { firstTime = time }
        if let last, time > last.time, frame > last.frame {
            // The world draws 1,000 things or more in a picture: run-summary.sh counts it from there too.
            if stage < .world, draws - last.draws >= 1000 * (frame - last.frame) {
                stage = .world
                detail = "In the first minutes the game may freeze for a while: more graphics are prepared."
            }
            let current = Double(frame - last.frame) / (time - last.time)
            realFPS = current
            samples.append(FPSSample(seconds: time - (firstTime ?? time), fps: current))
            if samples.count > 600 { samples.removeFirst(100) }
        }
        last = (time, frame, draws)
        if !generates { shownFPS = realFPS }
    }

    /// Seconds until the preparation is done, at the speed so far. Not told for the first moments, when it would be a guess.
    static func left(fraction: Double?, since: Date?, now: Date = Date()) -> Double? {
        guard let fraction, let since, fraction >= 0.03, fraction < 1 else { return nil }
        return now.timeIntervalSince(since) * (1 - fraction) / fraction
    }

    static func number(_ key: String, in line: String) -> Double? {
        guard let start = line.range(of: " \(key)=") else { return nil }
        return Double(line[start.upperBound...].prefix { $0.isNumber || $0 == "." })
    }

    /// Seconds of the day from the log's ISO timestamp (wraps at midnight, like run-summary.sh).
    static func seconds(_ line: String) -> Double? {
        guard let match = line.firstMatch(of: /^\d{4}-\d\d-\d\dT(\d\d):(\d\d):(\d\d\.\d+)Z/),
              let hours = Double(match.1), let minutes = Double(match.2), let seconds = Double(match.3) else { return nil }
        return hours * 3600 + minutes * 60 + seconds
    }

    /// Compiled parts (since `since`, when given) and all parts of a translation.
    static func translated(in folder: URL, since: Date? = nil) -> (done: Int, all: Int) {
        var done = 0, all = 0
        for case let file as URL in FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.contentModificationDateKey]) ?? .init() {
            if file.pathExtension == "o" {
                let made = (try? file.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
                if made >= since ?? .distantPast { done += 1 }
            }
            if file.pathExtension == "c" { all += 1 }
        }
        return (done, all)
    }

    /// The rows of run-summary.sh's "in short" part, which tester-report.sh puts on top of the report, in
    /// the launcher's words: frames and game.
    static func inShort(_ summary: String) -> [(name: String, value: String)] {
        guard let start = summary.range(of: "-- in short") else { return [] }
        return summary[start.lowerBound...].replacingOccurrences(of: "picture", with: "frame")
            .replacingOccurrences(of: "the title", with: "the game").split(separator: "\n", omittingEmptySubsequences: false).dropFirst()
            .prefix { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            .compactMap { line in
                let parts = line.split(separator: ":", maxSplits: 1)
                guard parts.count == 2 else { return nil }
                return (parts[0].trimmingCharacters(in: .whitespaces), parts[1].trimmingCharacters(in: .whitespaces))
            }
    }
}
