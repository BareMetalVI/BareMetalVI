import XCTest
@testable import BareMetalLauncher

final class SaveDirectoryTests: XCTestCase {
    @MainActor
    func testSelectSaveAndReturnToUsualDirectory() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game")
        try files.createDirectory(at: game, withIntermediateDirectories: true)
        try Data("<Game><TitleId>1234abcd</TitleId></Game>".utf8)
            .write(to: game.appendingPathComponent("MicrosoftGame.config"))

        let profile = root.appendingPathComponent("Existing Save")
        let storage = profile.appendingPathComponent("1234ABCD/storage")
        let otherTitle = profile.appendingPathComponent("ABCDEF12/storage")
        try files.createDirectory(at: otherTitle, withIntermediateDirectories: true)
        try Data([1]).write(to: otherTitle.appendingPathComponent("save"))

        let settings = SettingsStore(persisting: false)
        let model = AppModel(settings: settings, firstRunDemo: false)
        settings.data.gameFolder = game.path
        let usual = root.appendingPathComponent("Usual")
        settings.data.dataDirectory = usual.path
        XCTAssertEqual(settings.launchDataDirectory?.path, usual.path)

        model.selectSaveDirectory(profile)
        XCTAssertNotNil(model.saveMessage)
        XCTAssertEqual(settings.launchDataDirectory?.path, usual.path)

        try files.createDirectory(at: storage, withIntermediateDirectories: true)
        let save = storage.appendingPathComponent("save")
        try Data([2]).write(to: save)
        model.selectSaveDirectory(profile)
        XCTAssertNil(model.saveMessage)
        XCTAssertEqual(settings.launchDataDirectory?.path, profile.resolvingSymlinksInPath().path)
        XCTAssertEqual(settings.dataDirectory.path, usual.path)

        model.selectSaveDirectory(storage)
        XCTAssertNotNil(model.saveMessage)
        XCTAssertEqual(settings.launchDataDirectory?.path, profile.resolvingSymlinksInPath().path)

        let encoded = try JSONEncoder().encode(settings.data)
        settings.data = try JSONDecoder().decode(SettingsData.self, from: encoded)
        XCTAssertEqual(settings.launchDataDirectory?.path, profile.resolvingSymlinksInPath().path)
        let old = try JSONDecoder().decode(SettingsData.self, from: Data("{}".utf8))
        XCTAssertNil(old.saveDirectory)

        model.runner.state = .running
        model.useUsualSaveDirectory()
        XCTAssertNotNil(settings.selectedSaveDirectory)
        model.runner.state = .idle

        try files.removeItem(at: save)
        XCTAssertNotNil(SaveDirectory.problem(at: profile, gameFolder: game))
        model.useUsualSaveDirectory()
        XCTAssertNil(model.saveMessage)
        XCTAssertEqual(settings.launchDataDirectory?.path, usual.path)
        settings.data.dataDirectory = nil
        XCTAssertNil(settings.launchDataDirectory)
    }

    func testRejectsSavePathInsideGameOrRepository() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game")
        let repository = root.appendingPathComponent("Repository")
        let profile = root.appendingPathComponent("Profile")
        for folder in [game, repository, profile] {
            try files.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        try Data().write(to: repository.appendingPathComponent(".baremetal-root"))
        XCTAssertEqual(SaveDirectory.problem(at: game, gameFolder: game),
                       "Choose a save folder outside the game folder.")
        try files.createSymbolicLink(at: profile.appendingPathComponent("00000000"), withDestinationURL: repository)
        XCTAssertEqual(SaveDirectory.problem(at: profile, gameFolder: game),
                       "Choose a save folder outside the BareMetalVI repository.")
    }

    func testAcceptsGameSavesWithoutPersistentLocalStorage() throws {
        let files = FileManager.default
        let root = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? files.removeItem(at: root) }
        let game = root.appendingPathComponent("Game")
        let profile = root.appendingPathComponent("Profile")
        let provider = profile.appendingPathComponent("1234ABCD/saves/provider")
        try files.createDirectory(at: game, withIntermediateDirectories: true)
        try files.createDirectory(at: provider, withIntermediateDirectories: true)
        try Data("<Game xmlns=\"urn:test\"><TitleId>1234ABCD</TitleId></Game>".utf8)
            .write(to: game.appendingPathComponent("microsoftgame.config"))
        XCTAssertNil(SaveDirectory.problem(at: profile, gameFolder: game))
    }
}
