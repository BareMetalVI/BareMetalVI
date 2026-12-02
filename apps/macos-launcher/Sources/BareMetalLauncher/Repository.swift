import Foundation

enum Repository {
    static let remote = "https://github.com/BareMetalVI/BareMetalVI"

    static func resolve(savedPath: String?, startingAt directories: [URL]) -> URL? {
        if let savedPath {
            guard !savedPath.isEmpty else { return nil }
            return URL(fileURLWithPath: savedPath, isDirectory: true)
        }
        for directory in directories {
            var candidate = directory.standardizedFileURL
            while true {
                if isCheckout(candidate) { return candidate }
                if candidate.path == "/" { break }
                let parent = candidate.deletingLastPathComponent()
                if parent.path == candidate.path || parent.path.isEmpty { break }
                candidate = parent
            }
        }
        return nil
    }

    static func isCheckout(_ url: URL) -> Bool {
        let files = FileManager.default
        // Linked worktrees have a .git file in place of the clone's .git directory.
        return files.fileExists(atPath: url.appendingPathComponent(".git").path)
            && files.fileExists(atPath: url.appendingPathComponent("Cargo.toml").path)
            && files.fileExists(atPath: url.appendingPathComponent("tools/macos/run-native.sh").path)
    }

    static func problem(at url: URL?) -> String? {
        guard let url else { return "Choose your BareMetalVI clone or clone it to ~/BareMetalVI." }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              isDirectory.boolValue else { return "Repository folder missing: \(url.path)" }
        return isCheckout(url) ? nil : "This folder is not a BareMetalVI checkout: \(url.path)"
    }
}
