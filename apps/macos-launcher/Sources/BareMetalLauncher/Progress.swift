import Foundation

/// The next start does work that is done once: said before it begins.
struct LongStart: Equatable {
    /// The title's code has to be translated for the chosen size.
    var translate: Bool
    /// This version has not reached the world with these settings yet: its shaders are made.
    var shaders: Bool

    /// Whether run-native.sh has a finished translation for these switches: it writes the baked
    /// settings into `.settings` (native-binary.sh, lift_settings).
    /// shortcut: any copy of the title counts; two different copies on one Mac would need the hash of the executable.
    static func isTranslated(switches: [String: String], rays: Bool, root: URL) -> Bool {
        let output = switches["BAREMETAL_OUTPUT"] ?? (rays ? "1920x1080" : "1280x720")
        let scale = Float(switches["BAREMETAL_RENDER_SCALE"] ?? (rays ? "0.6667" : ""))
        let upscaler = switches["BAREMETAL_UPSCALER"] ?? "6"
        let folders = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        return folders.contains { folder in
            // A folder named after a checkout is from an older launcher; the script starts from it, but translates again.
            guard folder.lastPathComponent.firstMatch(of: /^[0-9a-f]{12}-[0-9a-f]{8}$/) != nil,
                  FileManager.default.fileExists(atPath: folder.appendingPathComponent(".inputs").path),
                  let text = try? String(contentsOf: folder.appendingPathComponent(".settings"), encoding: .utf8) else { return false }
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
            case .translate: "Translating the game's code"
            case .shaders: "Making shaders before the game starts"
            case .title: "The game starts"
            case .world: "In the world"
            }
        }
    }

    var stage = Stage.translate
    /// What the current step says about itself.
    var detail = ""
    /// The folder of a first translation: its files tell how far it is.
    var firstTranslation: URL?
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
            firstTranslation = URL(fileURLWithPath: String(folder.1), isDirectory: true)
            detail = "About 40 minutes, once for each size. You can use the Mac meanwhile."
        } else if line.hasPrefix("Updating the lifted title") || line.hasPrefix("Starting from this checkout's earlier lift") {
            detail = "Only what changed is translated again."
        } else if line.hasPrefix("Log: ") {
            stage = .shaders
            detail = "This can take 10 minutes or more the first time."
            firstTranslation = nil
        }
    }

    mutating func logLine(_ line: String) {
        if line.contains("shaders translated before the title") {
            let new = Self.number("translated", in: line) ?? 0
            detail = "\(Int(new)) shaders translated new. Now they are prepared for the graphics chip."
        } else if line.contains("compute pipelines made before the title") {
            stage = max(stage, .title)
            detail = "A dark window is normal here."
        } else if line.contains("shaders prewarmed"), stage < .world, let pending = Self.number("pending", in: line) {
            detail = pending > 0 ? "\(Int(pending)) shaders still to prepare. A dark window is normal here." : "A dark window is normal here."
        } else if line.contains("present interpolation: mode=Scene") {
            generates = true
            shownFPS = Self.number("presented_fps", in: line)
        } else if line.contains("native draws so far") {
            pictures(line)
        }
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
                detail = "In the first minutes the game may freeze for a while: more shaders are made."
            }
            let current = Double(frame - last.frame) / (time - last.time)
            realFPS = current
            samples.append(FPSSample(seconds: time - (firstTime ?? time), fps: current))
            if samples.count > 600 { samples.removeFirst(100) }
        }
        last = (time, frame, draws)
        if !generates { shownFPS = realFPS }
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

    /// Compiled and all parts of a first translation.
    static func translated(in folder: URL) -> (done: Int, all: Int) {
        var done = 0, all = 0
        for case let file as URL in FileManager.default.enumerator(at: folder, includingPropertiesForKeys: nil) ?? .init() {
            if file.pathExtension == "o" { done += 1 }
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
