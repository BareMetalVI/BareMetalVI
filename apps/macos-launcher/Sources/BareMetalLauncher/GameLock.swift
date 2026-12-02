import Foundation

/// The one-run-at-a-time lock the repository shares with terminal runs (#771).
///
/// AGENTS.md serialises game runs with `/usr/bin/lockf -k /tmp/baremetal-game.lock ... run-native.sh`;
/// lockf(1) holds an flock(2) on that file, so a launcher run that takes the same lock excludes
/// every terminal run started that way, and the other way round. The lock lives for the whole
/// run and releases with the process that holds it (flock frees on close), so a killed launcher
/// never strands the lock. run-native.sh itself stays lock-free: a lock taken inside the script
/// would deadlock under the documented lockf wrapper around it.
final class GameLock {
    /// The path AGENTS.md names; shared with terminal runs on the same machine.
    static let sharedPath = "/tmp/baremetal-game.lock"

    private var fd: Int32 = -1

    var isHeld: Bool { fd >= 0 }

    /// Tries to hold the lock without waiting: the lock, or the message the run shows.
    static func acquire(path: String = sharedPath) -> (lock: GameLock?, message: String?) {
        let fd = open(path, O_RDWR | O_CREAT, 0o666)
        guard fd >= 0 else {
            return (nil, "Could not open the game lock (\(path)): \(String(cString: strerror(errno))).")
        }
        if flock(fd, LOCK_EX | LOCK_NB) != 0 {
            let held = errno == EWOULDBLOCK
            let message = held
                ? "Another game run is in progress: it holds the game lock (\(path)). Stop it or wait for it to end; the game runs one at a time."
                : "Could not take the game lock (\(path)): \(String(cString: strerror(errno)))."
            close(fd)
            return (nil, message)
        }
        return (GameLock(fd: fd), nil)
    }

    private init(fd: Int32) {
        self.fd = fd
    }

    /// Lets the next run start. flock also frees when the process that holds it exits.
    func release() {
        guard fd >= 0 else { return }
        close(fd)
        fd = -1
    }

    deinit {
        release()
    }
}
