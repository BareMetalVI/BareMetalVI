import Foundation

struct SaveBackup: Identifiable, Equatable {
    var folder: URL
    var date: Date
    /// Made by Restore, of what was there before.
    var beforeRestore: Bool
    var id: String { folder.path }
}

/// Copies of the saves. A backup has the layout of a data folder, `<title>/saves`, so it can also be added as a save.
enum SaveBackups {
    private static let files = FileManager.default

    static func saves(in root: URL, game: URL) throws -> URL {
        root.appendingPathComponent("\(try SaveDirectory.titleID(in: game))/saves", isDirectory: true).resolvingSymlinksInPath()
    }

    static func hasSaves(_ saves: URL) -> Bool {
        !((try? files.contentsOfDirectory(at: saves, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []).isEmpty
    }

    static func list(in library: URL) -> [SaveBackup] {
        ((try? files.contentsOfDirectory(at: library, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []).compactMap { folder in
            let parts = folder.lastPathComponent.split(separator: " ", maxSplits: 1)
            guard folder.pathExtension != "part", let date = parts.first.flatMap({ name.date(from: String($0)) }) else { return nil }
            return SaveBackup(folder: folder, date: date, beforeRestore: parts.count > 1)
        }.sorted { $0.date > $1.date }
    }

    @discardableResult
    static func make(of root: URL, game: URL, library: URL, beforeRestore: Bool = false, now: Date = Date()) throws -> SaveBackup {
        let source = try saves(in: root, game: game)
        guard hasSaves(source) else { throw SaveError(message: "There are no saves yet. Play and save first.") }
        let folder = library.appendingPathComponent(name.string(from: now) + (beforeRestore ? " before-restore" : ""), isDirectory: true)
        // Complete or not there: a copy that was cut off is never listed.
        let part = folder.appendingPathExtension("part")
        try? files.removeItem(at: part)
        let target = part.appendingPathComponent("\(try SaveDirectory.titleID(in: game))", isDirectory: true)
        try files.createDirectory(at: target, withIntermediateDirectories: true)
        do {
            try files.copyItem(at: source, to: target.appendingPathComponent("saves"))
            try files.moveItem(at: part, to: folder)
        } catch {
            try? files.removeItem(at: part)
            throw error
        }
        return SaveBackup(folder: folder, date: now, beforeRestore: beforeRestore)
    }

    /// Puts a backup in place of the saves; what was there is backed up first.
    static func restore(_ backup: SaveBackup, to root: URL, game: URL, library: URL, now: Date = Date()) throws {
        let source = try saves(in: backup.folder, game: game), target = try saves(in: root, game: game)
        guard hasSaves(source) else { throw SaveError(message: "This backup holds no saves for your game.") }
        if hasSaves(target) { try make(of: root, game: game, library: library, beforeRestore: true, now: now) }
        try files.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        // Copied beside the saves first, so that the exchange itself cannot stop halfway.
        let new = target.deletingLastPathComponent().appendingPathComponent(".saves-new", isDirectory: true)
        try? files.removeItem(at: new)
        try files.copyItem(at: source, to: new)
        if files.fileExists(atPath: target.path) { _ = try files.replaceItemAt(target, withItemAt: new) } else { try files.moveItem(at: new, to: target) }
    }

    private static let name: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd-HH.mm.ss"
        return formatter
    }()
}
