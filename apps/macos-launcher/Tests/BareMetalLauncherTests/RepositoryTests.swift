import XCTest
@testable import BareMetalLauncher

final class RepositoryTests: XCTestCase {
    func testSavedPathWinsEvenWhenMissing() throws {
        try withTemporaryDirectory { root in
            try makeCheckout(at: root)
            let missing = root.appendingPathComponent("moved-clone", isDirectory: true)
            let resolved = Repository.resolve(savedPath: missing.path, startingAt: [root])

            XCTAssertEqual(resolved?.path, missing.path)
            XCTAssertEqual(Repository.problem(at: resolved), "Repository folder missing: \(missing.path)")
        }
    }

    func testFindsCheckoutAboveBundleOrExecutable() throws {
        try withTemporaryDirectory { root in
            try makeCheckout(at: root, linkedWorktree: true)
            let bundle = root.appendingPathComponent("apps/macos-launcher/build/Launcher.app", isDirectory: true)
            let executableDirectory = root.appendingPathComponent(".build/arm64/release", isDirectory: true)
            for start in [bundle, executableDirectory] {
                try FileManager.default.createDirectory(at: start, withIntermediateDirectories: true)
                XCTAssertEqual(Repository.resolve(savedPath: nil, startingAt: [start])?.path, root.path)
            }
        }
    }

    func testOutsideCheckoutLeavesRepositoryEmpty() throws {
        try withTemporaryDirectory { root in
            try Data().write(to: root.appendingPathComponent("Cargo.toml"))
            try FileManager.default.createDirectory(at: root.appendingPathComponent(".git"), withIntermediateDirectories: false)
            XCTAssertNil(Repository.resolve(savedPath: nil, startingAt: [root]))
        }
    }

    private func withTemporaryDirectory(_ body: (URL) throws -> Void) throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        try body(root)
    }

    private func makeCheckout(at root: URL, linkedWorktree: Bool = false) throws {
        let git = root.appendingPathComponent(".git")
        if linkedWorktree {
            try Data("gitdir: ../.git/worktrees/example".utf8).write(to: git)
        } else {
            try FileManager.default.createDirectory(at: git, withIntermediateDirectories: false)
        }
        try Data().write(to: root.appendingPathComponent("Cargo.toml"))
        let scripts = root.appendingPathComponent("tools/macos")
        try FileManager.default.createDirectory(at: scripts, withIntermediateDirectories: true)
        try Data().write(to: scripts.appendingPathComponent("run-native.sh"))
    }
}
