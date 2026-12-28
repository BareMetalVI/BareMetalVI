import SwiftUI
import XCTest
@testable import BareMetalLauncher

final class StartFailureTests: XCTestCase {
    func testGameProcessDetectionIncludesAnExitingProcess() {
        let otherProcesses = """
            17 1 /Applications/BareMetalVI Launcher.app/Contents/MacOS/BareMetalLauncher
            23 1 /tmp/baremetal-helper
            31 17 /tmp/target/release/baremetal
        """
        XCTAssertNil(GameRunner.gamePID(in: otherProcesses, launcher: 17), "the launcher's own shader cache warm-up")
        XCTAssertEqual(GameRunner.gamePID(in: otherProcesses + "\n  42     1 (baremetal)", launcher: 17), 42)
        XCTAssertEqual(GameRunner.gamePID(in: otherProcesses + "\n  51    40 /Volumes/Test SSD/baremetal.app/Contents/MacOS/baremetal", launcher: 17), 51)
    }

    /// Like a tester's output: hundreds of warnings of our own code around the one line that matters.
    private static let rust = """
        warning: unused variable: `connection`
           --> crates/baremetal-hle/src/net.rs:330:15
            |
        330 |         let connection = 1;
            |             ^^^^^^^^^^ help: if this is intentional, prefix it with an underscore: `_connection`
            |
            = note: `#[warn(unused_variables)]` (part of `#[warn(unused)]`) on by default

        """.components(separatedBy: "\n")
    private static let clang = """
        In file included from /lift/a/tu_1.c:1:
        /lift/a/rt.h:12:7: warning: unused variable 'x' [-Wunused-variable]
           12 |   int x; // error: not one
              |       ^
        /lift/a/rt.h:3:1: note: declared here
        1 warning generated.
        ld: warning: directory not found for option '-L/x'
        """.components(separatedBy: "\n")
    private static let warnings = (0..<120).flatMap { _ in rust + clang }
    private static let last = "The lift failed: see the output above. Run again to continue (the lift is incremental)."

    private func cause(_ lines: [String], game: String? = "/Volumes/New SSD/Game", connected: Bool = true) -> String? {
        StartFailure.cause(StartFailure.reason(lines), game: game, free: 1_000_000_000) { _ in connected }
    }

    func testFindsTheReasonBetweenWarnings() {
        XCTAssertEqual(StartFailure.withoutWarnings(Self.warnings), [])
        let full = "clang: error: unable to write /lift/a/tu_1.o: No space left on device"
        let lines = ["$ /bin/bash run-native.sh"] + Self.warnings + [full, "COMPILE FAILED /lift/a/tu_1.c"] + Self.warnings + [Self.last]
        XCTAssertEqual(StartFailure.reason(lines), [full, "COMPILE FAILED /lift/a/tu_1.c"])
        XCTAssertTrue(cause(lines)!.hasPrefix("The disk is full. Preparing the game needs about 5 GB"))

        let error = ["error[E0425]: cannot find value `y` in this scope", " --> src/main.rs:1:20", "  |", "1 | fn main(){ y }", "  |            ^"]
        XCTAssertEqual(StartFailure.reason(Self.warnings + error + [""] + Self.warnings + [Self.last]), error)
    }

    func testWithoutASignTheLastLinesAreShownAndNoCauseIsClaimed() {
        let plain = (0..<30).map { "step \($0)" }
        XCTAssertEqual(StartFailure.reason(plain + Self.warnings + [Self.last]), Array(plain.suffix(14)) + [Self.last])
        XCTAssertNil(cause(plain + Self.warnings + [Self.last]))
        XCTAssertNil(cause(["bash: /somewhere/else: Permission denied"]))
        XCTAssertNil(cause(["COMPILE FAILED /lift/a/tu_1.c"]))
        XCTAssertEqual(StartFailure.reason([]), [])
    }

    func testKeepsRefusalsWithTheirPath() {
        let refused = "  shasum: /Volumes/New SSD/Game/a.dll: Operation not permitted"
        let later = (0..<60).map { "COMPILE FAILED \($0)" }
        let reason = StartFailure.reason(Self.rust.dropLast() + [refused] + later)
        XCTAssertEqual(reason.first, refused)
        XCTAssertEqual(reason.count, 41)
        XCTAssertEqual(StartFailure.withoutWarnings(["warning: x", #"12 |  "Permission denied""#]), [])
    }

    func testFindsTheLineAboutDamagedFiles() {
        let line = "these game files are damaged, copy these again: a.rpf, b.rpf"
        XCTAssertEqual(StartFailure.damagedFiles(["build          known", "Error: " + line, "", "# exit code 1"]), line)
        XCTAssertNil(StartFailure.damagedFiles(["Error: something else", "# exit code 1"]))
    }

    /// The launcher's own start, with a script in place of the game that refuses 22 files, as run-native.sh would log it.
    @MainActor
    func testTheNamesOfAllDamagedFilesReachThePlayer() async throws {
        let checkout = FileManager.default.temporaryDirectory.appendingPathComponent("damaged \(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: checkout) }
        try FileManager.default.createDirectory(at: checkout.appendingPathComponent("tools/macos"), withIntermediateDirectories: true)
        let names = (0..<22).map { "a folder/another folder/archive number \($0).rpf" }
        let line = "these game files are damaged, copy these again: " + names.joined(separator: ", ")
        try """
            log="$PWD/run.log"
            echo "Log: $log"
            echo "Error: \(line)" >> "$log"
            echo "# exit code 1" >> "$log"
            exit 1
            """.write(to: checkout.appendingPathComponent("tools/macos/run-native.sh"), atomically: true, encoding: .utf8)
        // The launcher's own folder goes there too: a real start's output is not to be replaced.
        let home = getenv("CFFIXED_USER_HOME").map { String(cString: $0) }
        setenv("CFFIXED_USER_HOME", checkout.path, 1)
        defer { if let home { setenv("CFFIXED_USER_HOME", home, 1) } else { unsetenv("CFFIXED_USER_HOME") } }
        try XCTSkipUnless(Shell.supportDirectory.path.contains(checkout.lastPathComponent))
        let build = BuildInfo(path: checkout, commit: "abc", subject: "", sourceSupportsArm64: true, managed: false)
        let launch = GameRunner.Launch(build: build, gameFolder: checkout, arguments: [], switches: [:], presetName: "", protectGameFolder: false)
        let store = SettingsStore(persisting: false)
        let blockedRunner = GameRunner(gameProcess: { 42 })
        blockedRunner.launch(launch, store: store)
        XCTAssertEqual(blockedRunner.previousSessionPID, 42)
        XCTAssertEqual(blockedRunner.state, .idle)

        let runner = GameRunner(gameProcess: { nil })
        runner.launch(launch, store: store)
        for _ in 0..<100 where runner.isActive { try await Task.sleep(for: .milliseconds(100)) }
        XCTAssertEqual(runner.state, .finished(1))
        XCTAssertEqual(runner.failure?.cause, "T" + line.dropFirst())
        XCTAssertEqual(runner.failure?.reason, [line])
    }

    func testKnownCauses() {
        let file = "/Volumes/New SSD/Game/a.dll"
        XCTAssertTrue(cause(["cat: \(file): Operation not permitted"])!.contains("Files & Folders"))
        XCTAssertTrue(cause(["cat: \(file): Permission denied"])!.contains("Sharing & Permissions"))
        XCTAssertTrue(cause(["cat: \(file): No such file or directory"])!.contains("is missing"))
        XCTAssertTrue(cause(["cat: \(file): Input/output error"])!.contains("from its drive"))
        XCTAssertTrue(cause(["cat: \(file): No such file or directory"], connected: false)!.contains("“New SSD” is not connected"))
        XCTAssertTrue(cause(["xcrun: error: invalid active developer path (/Library/Developer/CommandLineTools)"])!.contains("xcode-select --install"))
    }

    func testReadsTheTitlesFirstBytes() throws {
        let files = FileManager.default, folder = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: folder) }
        let title = folder.appendingPathComponent("Game_x_Master.exe")
        try Data("MZ".utf8).write(to: title)
        XCTAssertNil(StartFailure.unreadable(in: folder))
        try files.setAttributes([.posixPermissions: 0], ofItemAtPath: title.path)
        let said = try XCTUnwrap(StartFailure.unreadable(in: folder))
        XCTAssertTrue(said.hasSuffix("Game_x_Master.exe: Permission denied"), said)
        XCTAssertNotNil(cause([said], game: folder.path))
        XCTAssertTrue(StartFailure.unreadable(in: folder.appendingPathComponent("gone"))!.hasSuffix("No such file or directory"))
    }

    /// The shape of a real output: the translator stops, and its reason is only in its own file.
    func testShowsWhyTheTranslatorStopped() throws {
        let log = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + " lift.log")
        defer { try? FileManager.default.removeItem(at: log) }
        try "functions 100\n  0x1234 not supported\nError: 3 stubbed functions not in the known list\n".write(to: log, atomically: true, encoding: .utf8)
        func output(_ build: String) -> [String] {
            ["Warning: with 16 GB of memory this is a first test. The title needs more than such a Mac has free: expect swapping.",
             "Lifting the title for the arm64 host into /Users/player/lift/0123456789ab-01234567"] + Self.warnings
                + ["    Finished `release` profile [optimized + debuginfo] target(s) in 0.07s", "  build          \(build)",
                   "  121 bytes changed; wrote /Users/player/lift/0123456789ab-01234567/input/title.exe", "01:16:12 lift title",
                   "01:16:25 lift FAILED title (see \(log.path))", Self.last]
        }
        let said = ["01:16:25 lift FAILED title (see \(log.path))", "The end of \(log.path):", "functions 100",
                    "  0x1234 not supported", "Error: 3 stubbed functions not in the known list"]
        let known = output("Series 1.0"), other = output("unknown")
        XCTAssertEqual(StartFailure.reason(known + StartFailure.translatorLog(known)), said)
        XCTAssertNil(cause(known + StartFailure.translatorLog(known)))
        XCTAssertEqual(StartFailure.reason(other + StartFailure.translatorLog(other)), ["  build          unknown"] + said)
        XCTAssertEqual(cause(other), TitleFile.unknown)
        // The newer script prints the same lines itself, before its last word.
        let newer = Array(known.dropLast() + StartFailure.translatorLog(known) + [Self.last])
        XCTAssertEqual(StartFailure.translatorLog(newer), [])
        XCTAssertEqual(StartFailure.reason(newer), said)
    }

    func testKnowsTheTitle() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        XCTAssertNil(TitleFile.read(in: folder))
        try Data("abc".utf8).write(to: folder.appendingPathComponent("Game_x_Master.exe"))
        let title = try XCTUnwrap(TitleFile.read(in: folder))
        XCTAssertEqual(title, TitleFile(fingerprint: "ba7816bf8f01", size: 3))
        XCTAssertTrue(title.warning!.contains("ba7816bf8f01") && title.warning!.contains("3 bytes"))
        XCTAssertNil(TitleFile(fingerprint: "e95020b2fa4a", size: 3).warning)
        let script = try String(contentsOf: testedRepository.appendingPathComponent("tools/macos/native-binary.sh"), encoding: .utf8)
        XCTAssertTrue(script.contains("KNOWN_TITLES=\"\(TitleFile.known.sorted().joined(separator: " "))\""))
        XCTAssertTrue(script.contains(TitleFile.unknown))
    }

    func testReadsWhatTheTranslatorSaid() throws {
        let log = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + " x.log")
        defer { try? FileManager.default.removeItem(at: log) }
        try "Error: bad image".write(to: log, atomically: true, encoding: .utf8)
        XCTAssertEqual(StartFailure.translatorLog(["12:00:00 lift FAILED a (see \(log.path))"]).last, "Error: bad image")
        XCTAssertEqual(StartFailure.translatorLog(["x"]), [])
    }

    func testTooLittleSpaceToPrepare() {
        XCTAssertNotNil(PreparationWarnings.space(small: false, free: 2_000_000_000))
        XCTAssertNil(PreparationWarnings.space(small: true, free: 2_000_000_000))
        XCTAssertNil(PreparationWarnings.space(small: false, free: 6_000_000_000))
        XCTAssertNil(PreparationWarnings.space(small: false, free: nil))
    }

    /// The box inside a page that scrolls itself: it keeps its height, opens at its end and has a way back up.
    @MainActor
    func testTheBoxOpensAtItsEnd() throws {
        let lines = (0..<3000).map { "line \($0)" }
        let host = NSHostingView(rootView: ScrollView { VStack { Text("above"); LogView(lines: lines, height: 200, limit: .max); Text("below") } }
            .frame(width: 600, height: 400))
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 600, height: 400), styleMask: .borderless, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.5))
        func all(_ view: NSView) -> [NSScrollView] { ((view as? NSScrollView).map { [$0] } ?? []) + view.subviews.flatMap(all) }
        let box = try XCTUnwrap(all(host).first { abs($0.frame.height - 200) < 1 }, "\(all(host).map(\.frame))")
        let document = try XCTUnwrap(box.documentView)
        XCTAssertGreaterThan(document.frame.height, 20_000)
        XCTAssertEqual(box.contentView.bounds.maxY, document.frame.height, accuracy: 30)
        XCTAssertLessThan(box.contentView.bounds.minX, 1)
    }
}
