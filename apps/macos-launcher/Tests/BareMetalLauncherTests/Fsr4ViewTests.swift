import SwiftUI
import XCTest
@testable import BareMetalLauncher

/// The FSR 4 choice with made-up Applications folders. BMVI_RENDER=<folder> also keeps the pictures.
final class Fsr4ViewTests: XCTestCase {
    private var place: URL!

    override func setUpWithError() throws {
        place = FileManager.default.temporaryDirectory.appendingPathComponent("Applications é \(UUID().uuidString)")
        try FileManager.default.createDirectory(at: place, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try FileManager.default.removeItem(at: place) }

    private func install(_ version: String) throws {
        let contents = place.appendingPathComponent("FSR4Mac.app/Contents")
        try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
        try PropertyListSerialization.data(fromPropertyList: ["CFBundleShortVersionString": version], format: .xml, options: 0)
            .write(to: contents.appendingPathComponent("Info.plist"))
    }

    @MainActor func testTheOpenPageFollowsTheAppAtEachReturn() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.operatingSystemVersion.majorVersion >= 26, "FSR 4 needs macOS 26")
        let model = AppModel(settings: SettingsStore(persisting: false))
        model.mac = ChoicesTests.m5Pro
        model.fsr4Places = [place]
        model.settings.data.cacheDirectory = place.path
        model.switches = SwitchCatalog.load(from: testedRepository)
        XCTAssertTrue(model.knowsFsr4)

        let size = CGSize(width: 960, height: 1900)
        let host = NSHostingView(rootView: ChoicesView().environment(model).environment(\.theme, Theme.dusk).background(Color(nsColor: .windowBackgroundColor)))
        let window = NSWindow(contentRect: .init(origin: .zero, size: size), styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: .aqua)
        window.contentView = host
        func picture(_ name: String) throws -> Data {
            RunLoop.main.run(until: Date().addingTimeInterval(0.6))
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            if let folder = ProcessInfo.processInfo.environment["BMVI_RENDER"] {
                try png.write(to: URL(fileURLWithPath: folder).appendingPathComponent("fsr4-\(name).png"))
            }
            return png
        }
        func comeBack() { NotificationCenter.default.post(name: NSApplication.didBecomeActiveNotification, object: NSApp) }

        let missing = try picture("missing")
        comeBack()
        XCTAssertEqual(try picture("missing"), missing, "nothing changed")
        try install("5.3")
        comeBack()
        let on = try picture("on")
        XCTAssertNotEqual(on, missing)
        try install("5.4")
        comeBack()
        let other = try picture("other-version")
        XCTAssertNotEqual(other, on)
        XCTAssertNotEqual(other, missing)
        try install("5.3")
        comeBack()
        XCTAssertEqual(try picture("on"), on)
    }
}
