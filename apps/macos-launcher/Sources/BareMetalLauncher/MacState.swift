import AppKit
import GameController
import IOKit.ps
import Observation
import UserNotifications

/// What to say before a long preparation; empty when nothing speaks against it.
struct PreparationWarnings {
    /// The guide asks for about 20 GB of free space.
    static let needed: Int64 = 20_000_000_000
    /// [M] 3.3 GB for the finished folder, 1 GB for building its tools, and some room.
    static let toPrepare: Int64 = 5_000_000_000

    /// Too little to finish the preparation; `small`: only what a new picture size changes, which needs next to nothing.
    static func space(small: Bool, free: Int64? = freeSpace) -> String? {
        guard !small, let free, free < toPrepare else { return nil }
        return "There is too little free space: preparing the game needs about \(toPrepare.byteText) on your Mac's own disk, and \(free.byteText) are free. Delete or move something first."
    }

    static func texts(onBattery: Bool, free: Int64?, small: Bool = false) -> [String] {
        var texts: [String] = []
        if onBattery { texts.append("Your Mac runs on its battery. Connect the power adapter first.") }
        if let space = space(small: small, free: free) { texts.append(space) }
        else if let free, free < needed { texts.append("Only \(free.byteText) are free. The game needs about \(needed.byteText).") }
        return texts
    }

    static func now(small: Bool) -> [String] { texts(onBattery: onBattery, free: freeSpace, small: small) }

    private static var onBattery: Bool {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let kind = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() else { return false }
        return kind as String == kIOPSBatteryPowerValue
    }

    /// Of the disk of the prepared game: its folder may be a link to another one.
    static var freeSpace: Int64? {
        let lift = Shell.supportDirectory.appendingPathComponent("lift").resolvingSymlinksInPath()
        let folder = FileManager.default.fileExists(atPath: lift.path) ? lift : Shell.home
        guard let values = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]) else { return nil }
        // Disks that are not APFS answer 0 to the first question.
        if let free = values.volumeAvailableCapacityForImportantUsage, free > 0 { return free }
        return values.volumeAvailableCapacity.map(Int64.init)
    }
}

/// Tells when a long step has ended. Asked for by the player beside that step, never at the start.
enum Notifier {
    /// A bare executable (swift run, tests) has no bundle, and the notification centre would stop the program.
    private static var center: UNUserNotificationCenter? {
        Bundle.main.bundleURL.pathExtension == "app" ? .current() : nil
    }

    static func ask() async -> Bool {
        (try? await center?.requestAuthorization(options: [.alert, .sound])) ?? false
    }

    static func allowed() async -> Bool {
        await center?.notificationSettings().authorizationStatus == .authorized
    }

    /// Shown only when the player allowed it.
    static func tell(_ title: String, _ text: String) {
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = text
        content.sound = .default
        center?.add(UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil))
    }
}

/// The connected game controller, by name.
@MainActor @Observable
final class ControllerWatch {
    var name: String?
    var isPlayStation = false
    private var observers: [NSObjectProtocol] = []

    func start() {
        guard observers.isEmpty else { return }
        for event in [Notification.Name.GCControllerDidConnect, .GCControllerDidDisconnect] {
            observers.append(NotificationCenter.default.addObserver(forName: event, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in self?.look() }
            })
        }
        look()
    }

    private func look() {
        let pad = GCController.controllers().first { $0.extendedGamepad != nil }
        name = pad.map { $0.vendorName ?? $0.productCategory }
        isPlayStation = pad?.extendedGamepad is GCDualSenseGamepad || pad?.extendedGamepad is GCDualShockGamepad
    }
}

/// Finds the folder with the game's executable, in places where people keep such folders.
enum GameFinder {
    /// Looked at only after the player agreed: macOS asks for some of them.
    static var likelyPlaces: [URL] {
        let home = ["Downloads", "Desktop", "Documents", "Games"].map { Shell.home.appendingPathComponent($0) }
        let drives = (try? FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: "/Volumes"), includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
        // The start volume is linked there too, and would be the whole disk.
        return home + drives.filter { $0.resolvingSymlinksInPath().path != "/" }
    }

    /// The folders with the game, nearest first; at most `depth` folders below `places`.
    static func find(in places: [URL], depth: Int = 3, limit: Int = 20_000) -> [URL] {
        var level = places, found: [URL] = [], seen = 0
        for remaining in stride(from: depth, through: 0, by: -1) {
            var next: [URL] = []
            for folder in level {
                seen += 1
                if seen > limit { return found }
                if AppModel.hasExecutable(folder) { found.append(folder); continue }
                guard remaining > 0 else { continue }
                let entries = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.isDirectoryKey, .isPackageKey, .isSymbolicLinkKey],
                                                                            options: .skipsHiddenFiles)) ?? []
                next += entries.filter {
                    let values = try? $0.resourceValues(forKeys: [.isDirectoryKey, .isPackageKey, .isSymbolicLinkKey])
                    return values?.isDirectory == true && values?.isPackage != true && values?.isSymbolicLink != true && $0.pathExtension.lowercased() != "exe"
                }
            }
            level = next
        }
        return found
    }
}
