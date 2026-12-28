import CryptoKit
import Foundation

/// The title's executable, told apart from other versions and damaged copies by its SHA-256.
struct TitleFile: Equatable, Sendable {
    /// The first 12 digits, as in the name of the folder of the prepared game.
    var fingerprint: String
    var size: Int64

    /// The same as KNOWN_TITLES in tools/macos/native-binary.sh.
    static let known: Set = ["e95020b2fa4a"]

    /// Reads the whole file, a part at a time; nil when it cannot be read.
    static func read(in folder: URL) -> TitleFile? {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.isRegularFileKey])) ?? []
        guard let title = files.first(where: AppModel.isGameFile), let file = try? FileHandle(forReadingFrom: title) else { return nil }
        var hash = SHA256(), size: Int64 = 0
        do {
            while try autoreleasepool(invoking: {
                guard let part = try file.read(upToCount: 4 << 20), !part.isEmpty else { return false }
                hash.update(data: part)
                size += Int64(part.count)
                return true
            }) {}
        } catch { return nil }
        return TitleFile(fingerprint: String(hash.finalize().map { String(format: "%02x", $0) }.joined().prefix(12)), size: size)
    }

    static let unknown = "This copy of the game is not the version this program was made for, or the file is damaged. Copy the game again; if it stays, it will probably not start."

    var warning: String? {
        Self.known.contains(fingerprint) ? nil : "\(Self.unknown) Its fingerprint is \(fingerprint), its size \(size.formatted()) bytes."
    }
}
