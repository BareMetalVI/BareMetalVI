import AppKit
import SwiftUI

/// Why a start or a preparation ended before the title: the lines that say it, out of an output full of compiler warnings.
struct StartFailure: Equatable {
    /// One sentence and what to do; nil when the output names no cause we know.
    var cause: String?
    var reason: [String]
    /// The whole output, in a file of its own.
    var file: URL

    static var logs: URL { Shell.supportDirectory.appendingPathComponent("logs", isDirectory: true) }

    init(cause: String? = nil, reason: [String], file: URL) {
        (self.cause, self.reason, self.file) = (cause, reason, file)
    }

    init(lines: [String], file: URL, game: String?) {
        reason = Self.reason(lines)
        cause = Self.cause(reason, game: game, free: PreparationWarnings.freeSpace) { FileManager.default.fileExists(atPath: $0) }
        self.file = file
    }

    /// The game's own line when it refuses to start with damaged files, from the end of its log.
    static func damagedFiles(_ log: [String]) -> String? {
        log.last { $0.hasPrefix("Error: ") && $0.contains("copy these again") }.map { String($0.dropFirst("Error: ".count)) }
    }

    static func read(_ file: URL) -> [String] {
        guard let data = try? Data(contentsOf: file), !data.isEmpty else { return [] }
        return Shell.stripEscapes(String(decoding: data, as: UTF8.self)).split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    /// An older lift-all.sh only names the file in which the translator said why it stopped: its last lines, to follow the output.
    static func translatorLog(_ lines: [String]) -> [String] {
        guard let match = lines.last(where: { $0.contains("lift FAILED") })?.firstMatch(of: /\(see (.+)\)/),
              !lines.contains("The end of \(match.1):") else { return [] }
        let said = withoutWarnings(read(URL(fileURLWithPath: String(match.1)))).filter { !$0.isEmpty }.suffix(20)
        return said.isEmpty ? [] : ["The end of \(match.1):"] + said
    }

    /// Really reads the title's first bytes: a folder can be listed and its files still be refused. In the system's words;
    /// nil when they can be read. The first time, macOS asks the player here and this waits for the answer.
    static func unreadable(in folder: URL) -> String? {
        func problem(_ path: String) -> String { "Could not read \(path): \(String(cString: strerror(errno)))" }
        guard let entries = opendir(folder.path) else { return problem(folder.path) }
        closedir(entries)
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        guard let name = names.first(where: { $0.lowercased().hasPrefix("game_") && $0.lowercased().hasSuffix("master.exe") }) else { return nil }
        let path = folder.appendingPathComponent(name).path
        let file = open(path, O_RDONLY)
        guard file >= 0 else { return problem(path) }
        defer { close(file) }
        var bytes = [UInt8](repeating: 0, count: 4096)
        return Darwin.read(file, &bytes, bytes.count) < 0 ? problem(path) : nil
    }

    // MARK: The lines that matter

    /// A line that belongs to the compiler message above it: source lines, carets, places, notes.
    private static func belongs(_ line: String) -> Bool {
        if line.contains(/^ +(Finished|Compiling|Building|Downloading|Downloaded|Updating|Locking)\s/) { return false } // cargo's own steps
        return line.allSatisfy(\.isWhitespace) || line.first == " " || line.first == "\t"
            || line.contains(/^(\d+ *\||\.\.\.$|note: |help: |\S.*:\d+:\d+: note: )/)
    }

    /// Refused access is never left out, wherever it stands; a source line that only quotes the words does not count.
    private static func isRefusal(_ line: String) -> Bool {
        (line.contains("Permission denied") || line.contains("Operation not permitted")) && !line.contains(/^\s*\d* *\|/)
    }

    static func withoutWarnings(_ lines: [String]) -> [String] {
        var kept: [String] = [], inWarning = false
        for line in lines {
            if line.contains(/^(ld: )?warning(\[.+?\])?: |^\S.*:\d+:\d+: warning: |^\d+ warnings? generated\.$/), !isRefusal(line) {
                inWarning = true
                // The files that lead to a clang warning stand above it.
                while let last = kept.last, last.hasPrefix("In file included from ") || last.hasPrefix("                 from ") { kept.removeLast() }
            } else if !inWarning || !belongs(line) || isRefusal(line) {
                inWarning = false
                kept.append(line)
            }
        }
        return kept
    }

    /// run-native.sh says it, and lift_input in every version.
    private static func isUnknownTitle(_ line: String) -> Bool {
        line == TitleFile.unknown || line.hasPrefix("Its fingerprint is ") || line.contains(/^ *build +unknown$/)
    }

    private static func isSign(_ line: String) -> Bool {
        // The command itself and the script's last word say only that something failed.
        if line.hasPrefix("$ ") || line.hasPrefix("The lift failed: see the output above") { return false }
        return isRefusal(line) || isUnknownTitle(line) || line.contains(/[Ee]rror(\[E\d+\])?: |\(os error \d+\)|FAILED|\bfatal: |panicked at|No space left|[Dd]isk full|No such file|Not a file: |Input\/output error|Device not configured|command not found|is missing|not installed|not executable|No compatible game|No input images|Undefined symbols|Killed: 9|[Cc]annot |[Cc]ould not |Failed to |--hardware-rays needs|invalid active developer path/)
    }

    /// The last lines that matter; without any, the last 15 that are no warnings.
    static func reason(_ lines: [String]) -> [String] {
        let kept = withoutWarnings(lines)
        var found: [String] = [], follows = 0, translator = 0
        for line in kept {
            // All of the translator's last lines count: 20 below their title.
            if line.contains(/^The end of .+:$/) { translator = 21 }
            if translator > 0, !line.hasPrefix("The lift failed: ") { translator -= 1 } else if isSign(line) { follows = line.contains("rror") ? 10 : 0 } else if follows > 0, belongs(line) { follows -= 1 } else { follows = 0; continue }
            found.append(line)
        }
        while found.last?.allSatisfy(\.isWhitespace) == true { found.removeLast() }
        if found.isEmpty { return Array(kept.filter { !$0.allSatisfy(\.isWhitespace) }.suffix(15)) }
        return found.dropLast(40).filter(isRefusal).suffix(5) + found.suffix(40)
    }

    // MARK: Known causes

    /// Only what `reason` itself shows. The first that fits: a full disk also makes compilers fail.
    static func cause(_ reason: [String], game: String?, free: Int64?, exists: (String) -> Bool) -> String? {
        func says(_ words: String..., in lines: [String]) -> Bool { lines.contains { line in words.contains { line.contains($0) } } }
        if says("No space left on device", "disk full", in: reason) {
            return "The disk is full. Preparing the game needs about \(PreparationWarnings.toPrepare.byteText)\(free.map { ", and \($0.byteText) are free now" } ?? ""). Delete or move something, then start again: what is done stays."
        }
        if says("invalid active developer path", "no developer tools were found", "command line tools are missing", in: reason) {
            return "Apple's command line tools are missing. Open Terminal, type xcode-select --install and press Return. When they are installed, start again."
        }
        for line in reason {
            if let drive = line.firstMatch(of: /\/Volumes\/([^\/\n:"']+)/), !exists("/Volumes/\(drive.1)") {
                return "The drive “\(drive.1)” is not connected any more. Connect it, then start again."
            }
        }
        if says("lift FAILED", in: reason), reason.contains(where: isUnknownTitle) { return TitleFile.unknown }
        let ofGame = reason.filter { line in game.map { line.contains($0) } ?? false }
        // macOS's own privacy switches answer with these words, the rights of a file with the ones below.
        if says("Operation not permitted", in: ofGame) {
            return "macOS does not let the launcher read your game folder. Open System Settings, Privacy & Security, Files & Folders, and turn on every switch of the launcher, also Removable Volumes. If they are on, turn them off and on again. Then start again."
        }
        if says("Permission denied", in: ofGame) {
            return "Your user may not read a file in your game folder. Click the folder in the Finder, choose File, Get Info, and allow yourself to read it under Sharing & Permissions. Look also at System Settings, Privacy & Security, Files & Folders: the launcher's switches must be on."
        }
        if says("Input/output error", "Device not configured", in: ofGame) {
            return "A file of the game could not be read from its drive. Connect the drive again, or copy the game to your Mac and choose that folder."
        }
        if says("No such file", "Not a file: ", in: ofGame) || says("No compatible game executable found", "No input images in", in: reason) {
            return "A file of the game is missing. Look whether your copy is complete, or choose its folder again."
        }
        return nil
    }
}

/// The reason first, then the whole output to look at or to give to somebody.
struct StartFailureView: View {
    @Environment(AppModel.self) private var model
    var failure: StartFailure
    @State private var everything: [String]?
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let cause = failure.cause {
                Text(cause).fontWeight(.medium).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
            Text(everything == nil ? "What the preparation or the start said about it:" : "Everything it said:").foregroundStyle(.secondary)
            LogView(lines: everything ?? failure.reason, height: everything == nil ? 180 : 300, limit: .max, opensAtEnd: (everything ?? failure.reason).count > 10)
                .id(everything == nil)
            HStack(spacing: 10) {
                Button(copied ? "Copied" : "Copy the full output", systemImage: "doc.on.doc") {
                    let text = HelpLog.text([("Start of the game", StartFailure.read(failure.file))], game: model.settings.data.gameFolder)
                    NSPasteboard.general.clearContents()
                    copied = NSPasteboard.general.setString(text, forType: .string)
                }
                Button(everything == nil ? "Show everything" : "Show less") { everything = everything == nil ? StartFailure.read(failure.file) : nil }
                if let build = model.selectedBuild {
                    Button("Make a tester report", systemImage: "doc.on.clipboard") {
                        Task { await model.runner.copyTesterReport(log: failure.file, checkout: build.path, switches: model.launchPlan.switches) }
                    }
                }
            }
            Text(model.runner.reportMessage ?? "Your user and computer name are taken out of what is copied. Nothing is sent.")
                .font(.callout).foregroundStyle(.secondary).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct StartFailureSheet: View {
    var failure: StartFailure
    var done: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Why it stopped").font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
            StartFailureView(failure: failure)
            HStack {
                Spacer()
                Button("Done", action: done).keyboardShortcut(.defaultAction).buttonStyle(.borderedProminent)
            }
        }
        .padding(24)
        .frame(width: 680)
    }
}
