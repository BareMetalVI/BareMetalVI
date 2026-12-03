import Foundation

struct SaveProfile: Codable, Identifiable, Equatable {
    var id = UUID()
    var name: String
    var path: String

    var folder: URL { URL(fileURLWithPath: path, isDirectory: true) }
}

enum SaveDirectory {
    static func problem(at folder: URL, gameFolder: URL) -> String? {
        let root = folder.resolvingSymlinksInPath().standardizedFileURL
        let game = gameFolder.resolvingSymlinksInPath().standardizedFileURL
        let files = FileManager.default
        guard let entries = try? files.contentsOfDirectory(atPath: game.path) else {
            return "The game folder is unavailable. Check it in General."
        }

        // The runtime uses Game/TitleId from MicrosoftGame.config and falls back to 00000000.
        let manifest = entries.first { $0.lowercased() == "microsoftgame.config" }.flatMap {
            try? String(contentsOf: game.appendingPathComponent($0), encoding: .utf8)
        }
        let document = manifest.flatMap { try? XMLDocument(xmlString: $0, options: .nodeLoadExternalEntitiesNever) }
        let nodes = try? document?.nodes(forXPath: "/*[name()='Game']/*[name()='TitleId']")
        let value = nodes?.first?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let titleID = String(format: "%08X", UInt32(value, radix: 16) ?? 0)
        let title = root.appendingPathComponent(titleID, isDirectory: true)
        let storage = title.appendingPathComponent("storage", isDirectory: true)
        let saves = title.appendingPathComponent("saves", isDirectory: true)
        let temp = title.appendingPathComponent("temp", isDirectory: true)
        let directories = [root, title, storage, saves, temp]
        let gamePath = game.path.lowercased()

        for directory in directories {
            let resolved = directory.resolvingSymlinksInPath().standardizedFileURL
            let path = resolved.path.lowercased()
            if path == gamePath || path.hasPrefix(gamePath + "/") {
                return "Choose a save folder outside the game folder."
            }
            var ancestor = resolved
            while ancestor.path != "/" {
                if files.fileExists(atPath: ancestor.appendingPathComponent(".baremetal-root").path) {
                    return "Choose a save folder outside the BareMetalVI repository."
                }
                ancestor.deleteLastPathComponent()
            }
        }

        guard [storage, saves].contains(where: { directory in
            guard let contents = try? files.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil, options: .skipsHiddenFiles
            ) else { return false }
            return !contents.isEmpty
        }) else {
            return "No save data for this game was found. Choose the folder containing \(titleID)."
        }
        guard directories.allSatisfy({ directory in
            var isDirectory: ObjCBool = false
            return !files.fileExists(atPath: directory.path, isDirectory: &isDirectory) ||
                (isDirectory.boolValue && files.isWritableFile(atPath: directory.path))
        }) else {
            return "Choose a save folder the game can write to."
        }
        return nil
    }
}
