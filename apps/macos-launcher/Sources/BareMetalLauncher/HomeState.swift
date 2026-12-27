import Foundation

/// What the Play button does next. Every state has exactly one next action and one sentence.
enum HomeState: Equatable, CaseIterable {
    case looking, setUp, folderGone, tooOld
    case closing, inGame, starting, preparing, updating
    case prepare, update, play, playAgain

    enum Action { case wait, setUp, chooseGame, showGame, pause, prepare, update, play }

    struct Facts: Equatable {
        var hasFolderPath = true
        /// nil while it is looked up.
        var folderReady: Bool? = true
        var hasVersion = true
        var versionRuns = true
        var lookingForVersions = false
        var gettingVersion = false
        var gameActive = false
        var gameClosing = false
        /// The game's own window is there.
        var gameHasWindow = false
        var preparing = false
        var needsPreparing = false
        var updateReady = false
        var lastRunFailed = false
    }

    init(_ f: Facts) {
        self = if f.gameClosing { .closing }
            else if f.preparing { .preparing }
            else if f.gameActive { f.gameHasWindow ? .inGame : .starting }
            else if f.gettingVersion { .updating }
            else if !f.hasFolderPath { .setUp }
            else if f.folderReady == false { .folderGone }
            else if f.folderReady == nil || (f.lookingForVersions && !f.hasVersion) { .looking }
            else if !f.hasVersion { .setUp }
            else if !f.versionRuns { .tooOld }
            else if f.updateReady { .update }
            else if f.needsPreparing { .prepare }
            else if f.lastRunFailed { .playAgain }
            else { .play }
    }

    var action: Action {
        switch self {
        case .looking, .closing: .wait
        case .setUp: .setUp
        case .folderGone: .chooseGame
        case .inGame: .showGame
        case .starting, .preparing, .updating: .pause
        case .prepare: .prepare
        case .tooOld, .update: .update
        case .play, .playAgain: .play
        }
    }

    var button: String {
        switch self {
        case .looking: "One Moment…"
        case .setUp: "Set Up"
        case .folderGone: "Choose Folder…"
        case .closing: "Closing…"
        case .inGame: "Return to the Game"
        case .starting, .updating: "Stop"
        case .preparing: "Pause"
        case .prepare: "Prepare"
        case .tooOld, .update: "Update"
        case .play: "Play"
        case .playAgain: "Play Again"
        }
    }

    var symbol: String {
        switch self {
        case .looking, .closing: "hourglass"
        case .setUp, .prepare: "gearshape.2.fill"
        case .folderGone: "folder"
        case .inGame: "arrow.up.forward.app.fill"
        case .starting, .updating: "stop.fill"
        case .preparing: "pause.fill"
        case .tooOld, .update: "arrow.down.circle.fill"
        case .play, .playAgain: "play.fill"
        }
    }

    var sentence: String {
        switch self {
        case .looking: "Looking at what is on your Mac."
        case .setUp: "A few short steps, then you can play."
        case .folderGone: "Your game folder cannot be opened. Connect its drive, or choose the folder again."
        case .tooOld: "This version cannot start any more. Update it to play."
        case .closing: "The game is closing. This can take a few seconds."
        case .inGame: "The game is running."
        case .starting: "The game is starting. You can leave this window open."
        case .preparing: "The game is being prepared. You can use the Mac meanwhile."
        case .updating: "The newest version is being put in place."
        case .prepare: "The game has to be prepared once before you can play."
        case .update: "A newer version is there. It takes a few minutes."
        case .play: "Everything is ready."
        case .playAgain: "The game closed by itself last time. Try again, or get help."
        }
    }
}
