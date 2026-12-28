import AppKit
import Foundation

/// The home screen's title, read at run time from the player's own game folder, and a background
/// picture of their choosing. No picture of the game is shown or copied.
struct GameArt: Equatable {
    var background: NSImage?
    var customBackgroundFailed = false
    var displayName: String?
    var backgroundColor: NSColor?

    static let empty = GameArt()

    private struct RawArt {
        var backgroundData: Data?
        var customBackgroundRequested = false
        var displayName: String?
        var backgroundColorHex: String?
    }

    /// Reads `MicrosoftGame.config` (any case) for the display name, and loads the backdrop
    /// selected by `style`:
    /// - `.gradient`: `background` stays `nil` so the stage draws the theme's top-to-bottom gradient.
    /// - `.custom`: loads `customImage` (setting `customBackgroundFailed` if unreadable).
    /// All disk I/O runs off the main thread so protected folders never block the UI.
    @MainActor
    static func load(gameFolder: URL?, style: BackdropStyle, customImage: URL?) async -> GameArt {
        let raw = await Task.detached(priority: .userInitiated) { () -> RawArt in
            var result = RawArt()
            if let gameFolder, let visuals = shellVisuals(in: gameFolder) {
                result.displayName = visuals["DefaultDisplayName"]
                result.backgroundColorHex = visuals["BackgroundColor"]
            }

            switch style {
            case .gradient:
                break
            case .custom:
                if let customImage {
                    result.customBackgroundRequested = true
                    result.backgroundData = try? Data(contentsOf: customImage)
                }
            }
            return result
        }.value

        var art = GameArt()
        art.displayName = raw.displayName
        art.backgroundColor = raw.backgroundColorHex.flatMap(color)

        if let decoded = raw.backgroundData.flatMap(decodeImage) {
            art.background = decoded
        } else if raw.customBackgroundRequested {
            art.customBackgroundFailed = true
        }
        return art
    }

    private static func decodeImage(_ data: Data) -> NSImage? {
        guard let image = NSImage(data: data),
              image.isValid,
              image.size.width > 0,
              image.size.height > 0 else { return nil }
        return image
    }

    private static func shellVisuals(in folder: URL) -> [String: String]? {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: folder.path),
              let name = names.first(where: { $0.lowercased() == "microsoftgame.config" }),
              let text = try? String(contentsOf: folder.appendingPathComponent(name), encoding: .utf8),
              let start = text.range(of: "<ShellVisuals", options: .caseInsensitive),
              let end = text[start.upperBound...].range(of: ">") else { return nil }
        let element = String(text[start.upperBound..<end.lowerBound])
        var attributes: [String: String] = [:]
        let pattern = try? NSRegularExpression(pattern: "([A-Za-z0-9]+)\\s*=\\s*\"([^\"]*)\"")
        for match in pattern?.matches(in: element, range: NSRange(element.startIndex..., in: element)) ?? [] {
            guard let key = Range(match.range(at: 1), in: element), let value = Range(match.range(at: 2), in: element) else { continue }
            attributes[String(element[key])] = String(element[value])
        }
        return attributes
    }

    private static func color(_ hex: String) -> NSColor? {
        let digits = hex.trimmingCharacters(in: CharacterSet(charactersIn: "#"))
        guard digits.count == 6, let value = Int(digits, radix: 16) else { return nil }
        return NSColor(srgbRed: CGFloat((value >> 16) & 0xFF) / 255, green: CGFloat((value >> 8) & 0xFF) / 255,
                       blue: CGFloat(value & 0xFF) / 255, alpha: 1)
    }
}
