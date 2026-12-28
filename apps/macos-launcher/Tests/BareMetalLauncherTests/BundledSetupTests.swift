import XCTest
@testable import BareMetalLauncher

/// The bridge to baremetal-setup, with a script in its place.
final class BundledSetupTests: XCTestCase {
    private func setup(_ script: String) throws -> BundledSetup {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("Setup é \(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        let program = folder.appendingPathComponent("baremetal-setup")
        try Data("#!/bin/bash\n\(script)\n".utf8).write(to: program)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: program.path)
        return BundledSetup(program: program)
    }

    func testCheckPassesTheGameAndThePicture() async throws {
        let setup = try setup(#"echo "{\"version\":1,\"items\":[{\"id\":\"game\",\"state\":\"ok\",\"title\":\"$1 $2 $3\",\"detail\":\"$BAREMETAL_OUTPUT\",\"action\":\"none\",\"value\":\"$4\"}]}""#)
        let report = await setup.check(game: URL(fileURLWithPath: "/Volumes/Süß/My Game"), environment: ["BAREMETAL_OUTPUT": "3840x2160"])
        let item = try XCTUnwrap(report?.items.first)
        XCTAssertEqual([item.title, item.detail, item.value], ["check --json --game", "3840x2160", "/Volumes/Süß/My Game"])
        let silent = try self.setup("exit 1")
        let none = await silent.check(game: nil, environment: [:])
        XCTAssertNil(none)
    }

    @MainActor func testRunReportsEachLineAndStops() async throws {
        let line = #"{"step":"'"$2"'","percent":7,"left_s":null,"state":"working","detail":"","action":"none"}"#
        let setup = try setup("trap 'exit 1' TERM\necho '\(line)'\necho noise\n[[ $2 == prepare ]] || exit 0\nwhile :; do sleep 0.1; done")
        var lines: [SetupLine] = []
        let ended = await setup.run("install_tools", game: nil, environment: [:]) { lines.append($0) }
        XCTAssertTrue(ended)
        XCTAssertEqual(lines.map(\.step), ["install_tools"])
        let stopped = await setup.run("prepare", game: nil, environment: [:]) { _ in setup.cancel() }
        XCTAssertFalse(stopped)
    }
}
