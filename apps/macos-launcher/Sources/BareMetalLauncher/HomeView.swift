import SwiftUI

/// The main window after the setup: four areas, Play first.
struct MainView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        NavigationSplitView {
            List(Area.allCases, selection: $model.area) { Label($0.title, systemImage: $0.symbol).tag($0) }
                .navigationSplitViewColumnWidth(min: 150, ideal: 180, max: 240)
        } detail: {
            AreaView(area: model.area ?? .play)
                .navigationTitle((model.area ?? .play).title)
        }
    }
}

struct AreaView: View {
    var area: Area

    var body: some View {
        switch area {
        case .play: HomeView()
        case .controls: ControlsView()
        case .saves: SavesPage()
        case .help: HelpView()
        }
    }
}

/// One big button that always does the next thing, one sentence, and three pictures to choose from.
struct HomeView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                hero
                VStack(alignment: .leading, spacing: 20) {
                    pictures
                    Divider()
                    facts
                }
                .padding(.horizontal, 24)
                .padding(.bottom, 24)
            }
        }
        .ignoresSafeArea(edges: .top)
    }

    /// Always dark: the art of the player's own copy, or a gradient, lies behind it.
    private var hero: some View {
        let state = model.homeState
        return VStack(alignment: .leading, spacing: 14) {
            Spacer(minLength: 70)
            Text(model.art.displayName ?? "BareMetalVI").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
            Text(state.sentence).font(.title3)
            if let more = extra(state) { Text(more).font(.body).opacity(0.85) }
            WorkProgress()
            HStack(spacing: 14) {
                Button { model.act() } label: {
                    Label(state.button, systemImage: state.symbol)
                        .font(.title2.weight(.semibold))
                        .frame(minWidth: 190)
                        .padding(.vertical, 5)
                }
                .mainButton(state.action != .pause)
                .disabled(state.action == .wait)
                second(state)
            }
            .padding(.top, 4)
        }
        .fixedSize(horizontal: false, vertical: true)
        .foregroundStyle(.white)
        .padding(24)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background { SceneBackground(theme: theme, art: model.art.background) }
        .clipped()
        .environment(\.colorScheme, .dark)
    }

    private func extra(_ state: HomeState) -> String? {
        if let failure = model.setup.failure, state == .prepare { return failure }
        if model.builds.jobFailed, state == .update || state == .tooOld { return "The last update did not finish. Try again, or play without it." }
        switch state {
        case .play: return model.longStart?.summary ?? model.runner.story
        case .playAgain: return model.startFailure?.cause ?? model.longStart?.summary
        case .prepare: return model.startFailure.map { $0.cause ?? "Preparing the game stopped before it was done." } ?? "It can take up to an hour. You can use the Mac meanwhile."
        case .folderGone: return model.selectionMessage ?? model.gameFolderProblem
        default: return nil
        }
    }

    @ViewBuilder
    private func second(_ state: HomeState) -> some View {
        switch state {
        case .update: Button("Play Without It") { model.play() }.controlSize(.extraLarge)
        case .prepare where model.startFailure != nil, .playAgain where model.startFailure != nil:
            Button("Why It Stopped…") { model.showingFailure = true }.controlSize(.extraLarge)
        case .playAgain: Button("Get Help") { model.area = .help }.controlSize(.extraLarge)
        case .inGame: Button("Close the Game") { model.runner.stop() }.controlSize(.extraLarge)
        case .preparing, .updating: NotifyButton().controlSize(.extraLarge)
        default: EmptyView()
        }
    }

    private var pictures: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Choose a picture").font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
            if [Preset.speed, .balanced, .quality].contains(where: { $0.measured(on: model.mac) != nil }) {
                Text("Fps means frames per second: the more, the smoother.").foregroundStyle(.secondary)
            }
            HStack(alignment: .top, spacing: 12) {
                ForEach([Preset.speed, .balanced, .quality]) { PictureCard(preset: $0) }
            }
            .fixedSize(horizontal: false, vertical: true)
            .disabled(model.isBusy)
            HStack(alignment: .firstTextBaseline) {
                Text(model.preset == .custom ? "Your own mix from More Options is on. Choose a picture to leave it."
                     : model.isBusy ? "You can change this when the game is closed." : "You can change this at any time.")
                    .foregroundStyle(.secondary)
                Spacer()
                Button("More Options…") { model.openSettings(.picture) }
            }
        }
    }

    private var facts: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(model.controllers.name.map { "\($0) is connected." } ?? "Keyboard and mouse. You can also connect a PlayStation or Xbox controller.",
                  systemImage: model.controllers.name == nil ? "keyboard" : "gamecontroller.fill")
            if let run = model.settings.history.first {
                Label("Last played \(run.started.formatted(.relative(presentation: .named))).", systemImage: "clock")
            }
            if let save = model.settings.selectedSaveProfile {
                Label("You play with the save “\(save.name)”.", systemImage: "folder")
            }
        }
        .foregroundStyle(.secondary)
    }
}

extension View {
    /// The one button of a screen. While work is under way the thing to do is to wait: stopping it is there, but
    /// neither stands out nor answers to Return.
    @ViewBuilder
    func mainButton(_ prominent: Bool) -> some View {
        if prominent {
            buttonStyle(.borderedProminent).controlSize(.extraLarge).keyboardShortcut(.defaultAction)
        } else {
            buttonStyle(.bordered).controlSize(.extraLarge)
        }
    }
}

/// How far the work under way is, and how long it still takes, as far as that is known.
struct WorkProgress: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let setup = model.setup, builds = model.builds, runner = model.runner
        if setup.running != nil {
            bar(setup.line?.percent.map { $0 / 100 }, setup.line?.step, timeLeft(setup.line?.left_s) ?? setup.line?.detail)
        } else if builds.job != nil {
            let done = builds.compiled > 0 && builds.expectedCrates > 0 ? min(Double(builds.compiled) / Double(builds.expectedCrates), 0.99) : nil
            bar(done, done == nil ? "Downloading" : "Putting it in place", nil)
        } else if runner.isActive, runner.state != .stopping {
            TimelineView(.periodic(from: .now, by: 5)) { context in
                let progress = runner.progress
                if progress.stage == .world {
                    Label("You have played for \(GeneralView.elapsed(from: runner.started, to: context.date)).", systemImage: "timer")
                } else {
                    bar(progress.fraction, progress.stage.title,
                        timeLeft(RunProgress.left(fraction: progress.fraction, since: progress.compiling?.since ?? runner.started, now: context.date)) ?? progress.detail)
                }
            }
        }
    }

    private func bar(_ value: Double?, _ title: String?, _ detail: String?) -> some View {
        ProgressView(value: value) {
            Text(title ?? "Starting")
        } currentValueLabel: {
            Text([value.map { $0.formatted(.percent.precision(.fractionLength(0))) }, detail].compactMap { $0 }.joined(separator: ", "))
                .monospacedDigit()
        }
        .progressViewStyle(.linear)
        .frame(maxWidth: 460)
    }
}

/// Asks for notifications at the moment they are of use; gone once they are allowed.
struct NotifyButton: View {
    @State private var allowed: Bool?
    @State private var refused = false

    var body: some View {
        Group {
            if allowed == true {
                Label("You get a notification when it is done.", systemImage: "bell.badge")
            } else if refused {
                Label("Notifications are off in System Settings.", systemImage: "bell.slash")
            } else {
                Button("Tell Me When It Is Done", systemImage: "bell") {
                    Task {
                        allowed = await Notifier.ask()
                        refused = allowed == false
                    }
                }
            }
        }
        .task { allowed = await Notifier.allowed() }
    }
}

struct PictureCard: View {
    @Environment(AppModel.self) private var model
    var preset: Preset

    var body: some View {
        let selected = model.preset == preset, best = model.recommended.preset == preset
        let summary = preset.summary(rays: Choices.hasRays(model.choiceContext)), here = preset.onThisMac(model.mac)
        let shape = RoundedRectangle(cornerRadius: 12, style: .continuous)
        Button { model.choose(preset) } label: {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: preset.symbol).font(.title2).foregroundStyle(.tint).frame(height: 24)
                    Spacer()
                    if selected { Image(systemName: "checkmark.circle.fill").font(.title3).foregroundStyle(.tint) }
                }
                Text(preset.title).font(.headline)
                Text(summary).font(.callout)
                Text(here).font(.callout).foregroundStyle(.secondary)
                Spacer(minLength: 0)
                if best { Label("Best for this Mac", systemImage: "star.fill").font(.callout.weight(.medium)).foregroundStyle(.tint) }
            }
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
            .padding(14)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(.quaternary.opacity(0.5), in: shape)
            .overlay(shape.strokeBorder(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.separator), lineWidth: selected ? 2 : 1))
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(preset.title). \(summary) \(here)\(best ? " Best for this Mac." : "")")
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

/// Before a start that does work once.
struct LongStartView: View {
    var start: LongStart
    var title: TitleFile?
    var go: () -> Void
    var cancel: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(start.title).font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
            Text("This happens once. Later starts are short.")
            VStack(alignment: .leading, spacing: 14) {
                if start.translate { step("gearshape.2", "First, the game is prepared", start.translateText) }
                if start.shaders {
                    step("moon.fill", "Then the window is dark", "For 10 minutes or more, with only a line that shows how far it is.")
                    step("play.fill", "Then you can play", "In the first minutes the picture may stop for a moment, again and again.")
                }
            }
            if let space = PreparationWarnings.space(small: !start.translate || start.small) {
                Label(space, systemImage: "externaldrive.badge.exclamationmark").fontWeight(.medium)
            }
            if start.translate, let warning = title?.warning { Label(warning, systemImage: "exclamationmark.triangle.fill").fontWeight(.medium) }
            if start.shaders {
                Label("Leave the game open while it is dark. It has not stopped.", systemImage: "hand.raised").fontWeight(.medium)
            }
            HStack {
                Spacer()
                Button("Not Now", role: .cancel, action: cancel).keyboardShortcut(.cancelAction)
                Button("Start", action: go).keyboardShortcut(.defaultAction).buttonStyle(.borderedProminent)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(24)
        .frame(width: 480)
    }

    private func step(_ symbol: String, _ title: String, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Image(systemName: symbol).foregroundStyle(.tint).frame(width: 24).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).fontWeight(.medium)
                Text(text).foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
