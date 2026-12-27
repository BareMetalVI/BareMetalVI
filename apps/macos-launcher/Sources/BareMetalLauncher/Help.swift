import Foundation

/// The log a player may give to somebody who helps, without names. It is only ever written where the player says.
enum HelpLog {
    struct Names {
        var home: String
        var user: [String]
        var host: [String]

        static var current: Names {
            let host = ProcessInfo.processInfo.hostName
            return Names(home: Shell.home.path, user: [NSUserName(), NSFullUserName()],
                         host: [Host.current().localizedName, host, host.split(separator: ".").first.map(String.init)].compactMap { $0 })
        }
    }

    /// Folders of any user, then the names where they stand alone: a short name inside a longer word stays.
    static func scrub(_ text: String, names: Names) -> String {
        func replace(_ value: String, _ mark: String, in text: String) -> String {
            guard value.count > 1 else { return text }
            return text.replacingOccurrences(of: "(?<![\\p{L}\\p{N}])" + NSRegularExpression.escapedPattern(for: value) + "(?![\\p{L}\\p{N}])",
                                             with: mark, options: [.regularExpression, .caseInsensitive])
        }
        var text = text.replacingOccurrences(of: names.home, with: "<home>")
            .replacingOccurrences(of: #"/Users/(?!Shared\b)[^/\s"']+"#, with: "<home>", options: .regularExpression)
            // The name may be one this Mac had in another network.
            .replacingOccurrences(of: #"(network name lookup blocked.*name="?)[^ "\n]+"#, with: "$1<computer>", options: .regularExpression)
        for host in names.host.sorted(by: { $0.count > $1.count }) { text = replace(host, "<computer>", in: text) }
        for user in names.user.sorted(by: { $0.count > $1.count }) { text = replace(user, "<name>", in: text) }
        return text
    }

    /// `sections` in this order, each cut to its first 300 and last 20,000 lines.
    static func text(_ sections: [(title: String, lines: [String])], names: Names = .current, game: String? = nil) -> String {
        let parts = sections.filter { !$0.lines.isEmpty }.map { section in
            let cut = section.lines.count - 20_300
            let lines = cut > 0 ? section.lines.prefix(300) + ["… \(cut) lines left out …"] + section.lines.suffix(20_000) : section.lines[...]
            return "== \(section.title)\n" + lines.joined(separator: "\n")
        }
        let text = scrub(parts.joined(separator: "\n\n") + "\n", names: names)
        return game.map { text.replacingOccurrences(of: scrub($0, names: names), with: "<game folder>") } ?? text
    }
}

/// The troubles Help has a button for.
enum Trouble: String, CaseIterable, Identifiable {
    case start, slow, sound
    var id: String { rawValue }
    var title: String {
        switch self {
        case .start: "The game does not start"
        case .slow: "The game is slow"
        case .sound: "The game has no sound"
        }
    }
    var symbol: String {
        switch self {
        case .start: "exclamationmark.triangle"
        case .slow: "tortoise"
        case .sound: "speaker.slash"
        }
    }
    var text: String {
        switch self {
        case .start: "The first time, the window stays dark for 10 minutes or more. That is normal: leave it open. If the game closes by itself, let the app look for the cause."
        case .slow: "The first minutes in a new place are always slower. Close other programs and connect the power adapter. If that is not enough, use the smoother picture."
        case .sound: "Look at the volume of your Mac and at the chosen speaker or headphones."
        }
    }
}
