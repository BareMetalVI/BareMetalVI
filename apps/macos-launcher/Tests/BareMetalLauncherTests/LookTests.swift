import AppKit
import XCTest
@testable import BareMetalLauncher

final class ThemeTests: XCTestCase {
    func testThemeLookupPreservesSavedAndHookIdentifiers() {
        XCTAssertEqual(Theme.named("neonSunset").id, "neonSunset")
        XCTAssertEqual(Theme.named("dusk").id, "neonSunset")
        XCTAssertEqual(Theme.named("oceanDrive").id, "oceanDrive")
        XCTAssertEqual(Theme.named("midnightChrome").id, "midnightChrome")
        XCTAssertEqual(Theme.named("titanium").id, "midnightChrome")
        XCTAssertEqual(Theme.named("unknown").id, Theme.dusk.id)
        XCTAssertEqual(Theme.all.map(\.id), ["neonSunset", "oceanDrive", "midnightChrome"])
    }
}

final class GameArtTests: XCTestCase {
    private func writePNG(color: NSColor, width: Int, height: Int, to url: URL) throws {
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: width,
            pixelsHigh: height,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else {
            XCTFail("Failed to allocate bitmap")
            return
        }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        color.setFill()
        NSRect(x: 0, y: 0, width: width, height: height).fill()
        NSGraphicsContext.restoreGraphicsState()
        guard let data = rep.representation(using: .png, properties: [:]) else {
            XCTFail("Failed to encode PNG")
            return
        }
        try data.write(to: url)
    }

    @MainActor
    func testBackgroundStylesPreferXbsSplashSupportGradientAndCustomImage() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("bm-art-test-\(UUID().uuidString)", isDirectory: true)
        let assetsDir = dir.appendingPathComponent("Assets", isDirectory: true)
        try FileManager.default.createDirectory(at: assetsDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let configSplashURL = dir.appendingPathComponent("other_splash.png")
        let xbsSplashURL = assetsDir.appendingPathComponent("xbs_splash.png")
        let logoURL = dir.appendingPathComponent("logo.png")
        let customURL = dir.appendingPathComponent("custom.png")
        try writePNG(color: .blue, width: 16, height: 9, to: configSplashURL)
        try writePNG(color: .purple, width: 24, height: 14, to: xbsSplashURL)
        try writePNG(color: .green, width: 12, height: 12, to: logoURL)
        try writePNG(color: .red, width: 32, height: 18, to: customURL)

        let config = """
        <Game>
          <ShellVisuals DefaultDisplayName="Test Title" SplashScreenImage="other_splash.png" Square150x150Logo="logo.png" BackgroundColor="#112233" />
        </Game>
        """
        try config.write(to: dir.appendingPathComponent("MicrosoftGame.config"), atomically: true, encoding: .utf8)

        // Default style is gameSplash, which prefers xbs_splash.png from the game folder.
        XCTAssertEqual(SettingsData().backgroundStyle, .gameSplash)
        let gameSplash = await GameArt.load(gameFolder: dir, style: .gameSplash, customImage: customURL)
        XCTAssertFalse(gameSplash.customBackgroundFailed)
        XCTAssertEqual(gameSplash.displayName, "Test Title")
        XCTAssertNotNil(gameSplash.logo)
        XCTAssertEqual(gameSplash.background?.size, NSSize(width: 24, height: 14))

        // Gradient mode returns nil background while keeping title metadata.
        let gradient = await GameArt.load(gameFolder: dir, style: .gradient, customImage: customURL)
        XCTAssertNil(gradient.background)
        XCTAssertFalse(gradient.customBackgroundFailed)
        XCTAssertEqual(gradient.displayName, "Test Title")
        XCTAssertNotNil(gradient.logo)

        // Custom mode loads the custom image.
        let withCustom = await GameArt.load(gameFolder: dir, style: .custom, customImage: customURL)
        XCTAssertFalse(withCustom.customBackgroundFailed)
        XCTAssertEqual(withCustom.displayName, "Test Title")
        XCTAssertEqual(withCustom.background?.size, NSSize(width: 32, height: 18))

        // Missing custom image flags failure and falls back to gradient (nil background).
        let brokenCustom = await GameArt.load(gameFolder: dir, style: .custom, customImage: dir.appendingPathComponent("missing.png"))
        XCTAssertTrue(brokenCustom.customBackgroundFailed)
        XCTAssertNil(brokenCustom.background)

        // Removing xbs_splash.png falls back to SplashScreenImage from MicrosoftGame.config.
        try FileManager.default.removeItem(at: xbsSplashURL)
        let fallbackSplash = await GameArt.load(gameFolder: dir, style: .gameSplash, customImage: nil)
        XCTAssertEqual(fallbackSplash.background?.size, NSSize(width: 16, height: 9))

        // AppModel.loadArt() switches cleanly across all three styles.
        let model = AppModel(settings: SettingsStore(persisting: false))
        model.settings.data.gameFolder = dir.path
        model.settings.data.backgroundImage = customURL.path
        model.settings.data.backgroundStyle = .gameSplash
        await model.loadArt()
        XCTAssertEqual(model.art.background?.size, NSSize(width: 16, height: 9))

        model.settings.data.backgroundStyle = .gradient
        await model.loadArt()
        XCTAssertNil(model.art.background)

        model.settings.data.backgroundStyle = .custom
        await model.loadArt()
        XCTAssertEqual(model.art.background?.size, NSSize(width: 32, height: 18))

        // Legacy settings JSON without backgroundStyle defaults to custom if backgroundImage is set, else gameSplash.
        let legacyWithCustom = try JSONDecoder().decode(SettingsData.self, from: Data(#"{"backgroundImage":"/tmp/a.png"}"#.utf8))
        XCTAssertEqual(legacyWithCustom.backgroundStyle, .custom)
        let legacyDefault = try JSONDecoder().decode(SettingsData.self, from: Data("{}".utf8))
        XCTAssertEqual(legacyDefault.backgroundStyle, .gameSplash)
    }
}
