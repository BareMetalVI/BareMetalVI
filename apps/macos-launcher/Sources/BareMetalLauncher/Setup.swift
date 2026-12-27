import Foundation

/// `baremetal-setup` beside the launcher's own program in the app (apps/baremetal-setup, put there by build-app.sh).
struct BundledSetup: SetupService {
    /// nil when the launcher was built without it (`swift run`).
    var program = Bundle.main.url(forAuxiliaryExecutable: "baremetal-setup")

    /// The step under way: one at a time in the whole launcher.
    @MainActor private static var step: StreamingProcess?

    private static func arguments(_ words: [String], game: URL?) -> [String] {
        words + ["--json"] + (game.map { ["--game", $0.path] } ?? [])
    }

    private static func merged(_ environment: [String: String]) -> [String: String] {
        Shell.environment().merging(environment) { _, own in own }
    }

    func check(game: URL?, environment: [String: String]) async -> SetupReport? {
        guard let program else { return nil }
        let result = await Shell.run(program.path, Self.arguments(["check"], game: game), environment: Self.merged(environment))
        return try? JSONDecoder().decode(SetupReport.self, from: Data(result.output.utf8))
    }

    @MainActor func run(_ action: String, game: URL?, environment: [String: String],
                        onLine: @escaping @MainActor (SetupLine) -> Void) async -> Bool {
        guard let program, Self.step == nil else { return false }
        let step = StreamingProcess(executable: program.path, arguments: Self.arguments(["run", action], game: game),
                                    directory: nil, environment: Self.merged(environment))
        Self.step = step
        defer { Self.step = nil }
        return await withCheckedContinuation { continuation in
            do {
                try step.start(onLine: { line in
                    if let line = try? JSONDecoder().decode(SetupLine.self, from: Data(line.utf8)) { onLine(line) }
                }, onExit: { continuation.resume(returning: $0 == 0) })
            } catch {
                continuation.resume(returning: false)
            }
        }
    }

    /// The program stops what it started, then ends; its next call goes on from there.
    @MainActor func cancel() { Self.step?.signal(SIGTERM) }
}
