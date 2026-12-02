import Foundation

/// "Recommended for this Mac": quick settings chosen from the Mac's memory and GPU cores, with
/// a reason for each choice the tester can read before applying them (#771). It changes only the
/// console profile, graphics, memory, ray tracing and shader warm-up; audio, the statistics
/// overlay and the window stay as the tester set them.
struct MacRecommendation: Equatable {
    var console: ConsoleModel
    var quality: QuickSettings.Quality
    var memory: QuickSettings.Memory
    var rayTracing: Bool
    var warmup: QuickSettings.Warmup
    /// One line per choice, in the order the quick settings panel shows them.
    var reasons: [String]

    static func make(physicalMemory: UInt64, gpuCores: Int?) -> MacRecommendation {
        let gib = physicalMemory >> 30
        let consoleLabel = ConsoleModel.automaticProfile(physicalMemory: physicalMemory, gpuCores: gpuCores).label
        var reasons = ["Console profile: \(consoleLabel)."]

        // The world runs at a few frames a second on every Mac measured so far, and the GPU
        // limits first on M1-class chips; the smallest output costs least. Only chips with 30 or
        // more GPU cores (Max class) are offered the middle size.
        let quality: QuickSettings.Quality
        if let gpuCores, gpuCores >= 30 {
            quality = .balanced
            reasons.append("Graphics: Balanced (936p). \(gpuCores) GPU cores can afford a larger picture.")
        } else {
            quality = .performance
            let cores = gpuCores.map { "\($0) GPU cores" } ?? "An unknown GPU core count"
            reasons.append("Graphics: Performance (720p). \(cores): the smallest picture keeps the frame rate up.")
        }

        // Lean caps host texture copies for 16 GB Macs (#623); 24 GB and up keep the standard limits.
        let memory: QuickSettings.Memory = gib < 24 ? .lean : .standard
        reasons.append(memory == .lean
            ? "Memory: Lean. \(gib) GB of RAM: texture copies are capped at 3 GiB."
            : "Memory: Standard. \(gib) GB of RAM is enough for the standard limits.")

        reasons.append("Ray tracing: off. It is experimental and can stop the world from loading (#920).")
        reasons.append("Shader warm-up: Smooth play. Last runs' shaders are ready before the game starts.")
        return MacRecommendation(console: .automatic, quality: quality, memory: memory,
                                 rayTracing: false, warmup: .smooth, reasons: reasons)
    }

    /// The tester's settings with this recommendation applied.
    func applied(to quick: QuickSettings) -> QuickSettings {
        var quick = quick
        quick.quality = quality
        quick.memory = memory
        quick.rayTracing = rayTracing
        quick.warmup = warmup
        return quick
    }
}
