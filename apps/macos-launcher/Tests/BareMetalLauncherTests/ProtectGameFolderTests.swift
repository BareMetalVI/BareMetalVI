import XCTest
@testable import BareMetalLauncher

final class ProtectGameFolderTests: XCTestCase {
    private let variable = "BAREMETAL_PROTECT_GAME_DIR"
    private var checkout: URL!
    private let game = URL(fileURLWithPath: "/Volumes/My \"Big\" Drive/it's the game")

    override func setUpWithError() throws {
        checkout = FileManager.default.temporaryDirectory.appendingPathComponent("protect \(UUID().uuidString)")
        try FileManager.default.createDirectory(at: checkout.appendingPathComponent("tools/macos"), withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try FileManager.default.removeItem(at: checkout) }

    /// The command and the variable, with a value of the player's own there before.
    private func command(script: String, protect: Bool) throws -> (executable: String, arguments: [String], variable: String?) {
        try script.write(to: checkout.appendingPathComponent("tools/macos/run-native.sh"), atomically: true, encoding: .utf8)
        let build = BuildInfo(path: checkout, commit: "abc", subject: "", sourceSupportsArm64: true, managed: false)
        let launch = GameRunner.Launch(build: build, gameFolder: game, arguments: ["--hardware-rays"], switches: [:],
                                       presetName: "", protectGameFolder: protect)
        var environment = [variable: ""]
        let made = GameRunner.command(launch, environment: &environment)
        return (made.executable, made.arguments, environment[variable])
    }

    private var plain: [String] { ["tools/macos/run-native.sh", "--hardware-rays", game.path] }

    func testAScriptThatKnowsTheVariableGuardsTheFolderItself() throws {
        let start = try command(script: "dir=${\(variable):-}", protect: true)
        XCTAssertEqual(start.executable, "/bin/bash")
        XCTAssertEqual(start.arguments, plain)
        XCTAssertEqual(start.variable, "/Volumes/My \"Big\" Drive/it's the game")
    }

    func testAnOlderScriptIsWrapped() throws {
        let start = try command(script: "exec baremetal", protect: true)
        XCTAssertEqual(start.executable, "/usr/bin/sandbox-exec")
        XCTAssertEqual(start.arguments, [
            "-p", #"(version 1) (allow default) (deny file-write* (subpath "/Volumes/My \"Big\" Drive/it's the game"))"#, "/bin/bash",
        ] + plain)
        XCTAssertNil(start.variable)
    }

    func testOffIsNeither() throws {
        for script in ["dir=${\(variable):-}", "exec baremetal"] {
            let start = try command(script: script, protect: false)
            XCTAssertEqual(start.executable, "/bin/bash")
            XCTAssertEqual(start.arguments, plain)
            XCTAssertNil(start.variable)
        }
    }
}
