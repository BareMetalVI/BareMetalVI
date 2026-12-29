import SwiftUI

/// The main window after setup: native macOS Liquid Glass sidebar with four areas (Play first),
/// unified toolbar, and Dusk full-bleed hero canvas.
struct MainView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @State private var showTuneDrawer = false

    var body: some View {
        @Bindable var model = model
        NavigationSplitView {
            List(Area.allCases, selection: $model.area) { area in
                Label(area.title, systemImage: area.symbol).tag(area)
            }
            .listStyle(.sidebar)
            .tint(theme.accent)
            .navigationSplitViewColumnWidth(min: 170, ideal: 200, max: 240)
        } detail: {
            AreaView(area: model.area ?? .play, showTuneDrawer: $showTuneDrawer)
                .navigationTitle((model.area ?? .play).title)
                .toolbar {
                    ToolbarItem(placement: .automatic) {
                        Spacer()
                    }
                    ToolbarItemGroup(placement: .primaryAction) {
                        Button("Settings", systemImage: "gearshape") {
                            model.openSettings(.general)
                        }
                        .help("Settings (⌘,)")

                        if (model.area ?? .play) == .play {
                            Button(
                                showTuneDrawer ? "Hide Options" : "Tune",
                                systemImage: "slider.horizontal.3"
                            ) {
                                withAnimation(.snappy(duration: 0.26)) {
                                    showTuneDrawer.toggle()
                                }
                            }
                            .keyboardShortcut("i", modifiers: [.command, .option])
                            .help("Toggle picture and sound options (⌥⌘I)")
                        }
                    }
                }
        }
        .navigationSplitViewStyle(.balanced)
        .launcherHiddenToolbarBackground()
        .tint(theme.accent)
    }
}

struct AreaView: View {
    var area: Area
    @Binding var showTuneDrawer: Bool

    var body: some View {
        switch area {
        case .play: HomeView(showTuneDrawer: $showTuneDrawer)
        case .controls: ControlsView()
        case .saves: SavesPage()
        case .help: HelpView()
        }
    }
}

/// Full-bleed Dusk hero canvas: centered BareMetal VI emblem + bold primary action on the left,
/// floating Liquid Glass performance card (or expandable Options drawer) on the right.
struct HomeView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Binding var showTuneDrawer: Bool
    @State private var primaryHover = false

    init(showTuneDrawer: Binding<Bool> = .constant(false)) {
        _showTuneDrawer = showTuneDrawer
    }

    var body: some View {
        ZStack {
            SceneBackground(theme: theme, art: model.art.background)
                .launcherBackgroundExtension()
                .ignoresSafeArea()

            GeometryReader { proxy in
                let compact = proxy.size.width < 760
                let logoHeight = min(220, max(144, proxy.size.height * (compact ? 0.21 : 0.26)))
                let drawerWidth = min(480, max(380, proxy.size.width * 0.46))
                let cardWidth: CGFloat = min(420, max(320, proxy.size.width * 0.44))
                let leftWidth: CGFloat = min(330, max(250, proxy.size.width * 0.36))

                if compact {
                    ScrollView {
                        VStack(spacing: 24) {
                            heroLeftColumn(logoHeight: logoHeight)
                                .frame(maxWidth: 360)
                            if showTuneDrawer {
                                tuneDrawer
                                    .frame(maxWidth: 460, minHeight: 460)
                            } else {
                                performanceCard
                                    .frame(maxWidth: 440)
                            }
                        }
                        .padding(.top, 56)
                        .padding(.horizontal, 24)
                        .padding(.bottom, 28)
                        .frame(maxWidth: .infinity)
                    }
                    .foregroundStyle(theme.inkPrimary)
                } else {
                    // Fixed column widths let the flexible Spacers absorb NavigationSplitView
                    // sidebar open/close animations with zero card squish or text reflow.
                    HStack(alignment: .center, spacing: 24) {
                        Spacer(minLength: 14)

                        heroLeftColumn(logoHeight: logoHeight)
                            .frame(width: leftWidth)

                        Spacer(minLength: 18)

                        ZStack {
                            if showTuneDrawer {
                                tuneDrawer
                                    .frame(width: drawerWidth)
                                    .frame(maxHeight: .infinity)
                                    .padding(.top, 52)
                                    .padding(.bottom, 16)
                                    .transition(reduceMotion ? .opacity : .asymmetric(
                                        insertion: .move(edge: .trailing).combined(with: .opacity),
                                        removal: .move(edge: .trailing).combined(with: .opacity)
                                    ))
                            } else {
                                performanceCard
                                    .frame(width: cardWidth)
                                    .transition(.scale(scale: 0.97).combined(with: .opacity))
                            }
                        }
                        .animation(reduceMotion ? nil : .snappy(duration: 0.26), value: showTuneDrawer)

                        Spacer(minLength: showTuneDrawer ? 0 : 14)
                    }
                    .padding(.horizontal, showTuneDrawer ? 16 : 24)
                    .frame(width: proxy.size.width, height: proxy.size.height)
                    .foregroundStyle(theme.inkPrimary)
                }
            }
        }
        .environment(\.colorScheme, .dark)
        .ignoresSafeArea(.container, edges: .top)
    }

    // MARK: - Left Column: Centered BareMetal VI Emblem + Primary CTA

    private func heroLeftColumn(logoHeight: CGFloat) -> some View {
        let state = model.homeState
        let isProminent = state.action != .pause
        let isStop = state.action == .pause
        return VStack(alignment: .center, spacing: 0) {
            Wordmark(theme: theme, size: logoHeight)

            VStack(alignment: .center, spacing: 4) {
                Label(model.mac.text, systemImage: "cpu")
                if let build = model.selectedBuild {
                    Label("\(build.label) · \(build.commit)", systemImage: "hammer")
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(theme.inkSecondary)
            .multilineTextAlignment(.center)
            .padding(.top, 10)

            Text(state.sentence)
                .font(.system(size: 13.5, weight: .medium))
                .foregroundStyle(theme.inkPrimary.opacity(0.92))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 12)

            if let more = extra(state) {
                Text(more)
                    .font(.system(size: 12))
                    .foregroundStyle(theme.inkSecondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 4)
            }

            WorkProgress()
                .padding(.top, 12)

            Button { model.act() } label: {
                HStack(spacing: 10) {
                    Image(systemName: state.symbol)
                        .font(.system(size: 15, weight: .bold))
                    Text(state.button)
                        .font(.system(size: 16, weight: .bold))
                        .lineLimit(1)
                    Spacer(minLength: 8)
                    if isProminent && state.action != .wait {
                        Text("↩")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(theme.playInk.opacity(0.75))
                            .accessibilityHidden(true)
                    }
                }
                .padding(.horizontal, 22)
                .frame(maxWidth: .infinity)
                .frame(height: 50)
            }
            .buttonStyle(LaunchButtonStyle(
                top: isStop ? theme.stopTop : theme.playTop,
                bottom: isStop ? theme.stopBottom : theme.playBottom,
                ink: isStop ? .white : theme.playInk,
                hovering: primaryHover && state.action != .wait
            ))
            .onHover { primaryHover = $0 }
            .keyboardShortcut(isProminent ? .defaultAction : .none)
            .disabled(state.action == .wait)
            .opacity(state.action == .wait ? 0.5 : 1)
            .padding(.top, 18)

            second(state)
                .padding(.top, 10)

            facts
                .padding(.top, 16)
        }
        .shadow(color: .black.opacity(0.7), radius: 3, y: 1)
    }

    // MARK: - Right Floating Liquid Glass Performance Card

    private var performanceCard: some View {
        let shape = RoundedRectangle(cornerRadius: 22, style: .continuous)
        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("PERFORMANCE PROFILE")
                    .font(.system(size: 11, weight: .bold))
                    .tracking(1.1)
                    .foregroundStyle(theme.accentSoft)
                Spacer()
                if [Preset.speed, .balanced, .quality].contains(where: { $0.measured(on: model.mac) != nil }) {
                    Text("Measured fps")
                        .font(.system(size: 11))
                        .foregroundStyle(theme.inkSecondary)
                }
            }

            Grid(horizontalSpacing: 8, verticalSpacing: 8) {
                GridRow { HeroPresetTile(preset: .speed); HeroPresetTile(preset: .balanced) }
                GridRow { HeroPresetTile(preset: .quality); HeroPresetTile(preset: .custom) }
            }
            .fixedSize(horizontal: false, vertical: true)
            .disabled(model.isBusy)

            Hairline()

            HStack(spacing: 10) {
                Text(model.preset == .custom
                     ? "Custom mix from More Options."
                     : (model.isBusy ? "Close game to change." : "Best for this Mac: \(model.recommended.preset.title)"))
                    .font(.system(size: 12))
                    .foregroundStyle(theme.inkSecondary)
                    .lineLimit(1)
                Spacer(minLength: 6)
                Button {
                    withAnimation(reduceMotion ? nil : .snappy(duration: 0.26)) {
                        showTuneDrawer = true
                    }
                } label: {
                    Text("More Options")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 5)
                        .background(Color.white.opacity(0.12), in: Capsule(style: .continuous))
                        .overlay(Capsule(style: .continuous).strokeBorder(Color.white.opacity(0.18), lineWidth: 1))
                }
                .buttonStyle(.plain)
            }
        }
        .padding(20)
        .background(theme.canvasBottom.opacity(0.42), in: shape)
        .launcherGlass(in: shape, variant: .regular)
    }

    // MARK: - Right Floating Liquid Glass Tuning Drawer

    private var tuneDrawer: some View {
        let shape = RoundedRectangle(cornerRadius: 22, style: .continuous)
        return VStack(spacing: 0) {
            HStack(spacing: 10) {
                Label("Picture and Sound", systemImage: "slider.horizontal.3")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Spacer()
                Button("Close", systemImage: "xmark.circle.fill") {
                    withAnimation(reduceMotion ? nil : .snappy(duration: 0.26)) {
                        showTuneDrawer = false
                    }
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
                .font(.system(size: 16))
                .foregroundStyle(theme.inkSecondary)
                .help("Hide panel (⌥⌘I)")
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 13)

            Hairline()

            ChoicesView()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(theme.sheetDark.opacity(0.86), in: shape)
        .launcherGlass(in: shape, variant: .regular)
        .clipShape(shape)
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
        case .update:
            heroSecondaryButton("Play Without It") { model.play() }
        case .prepare where model.startFailure != nil, .playAgain where model.startFailure != nil:
            heroSecondaryButton("Why It Stopped…") { model.showingFailure = true }
        case .playAgain:
            heroSecondaryButton("Get Help") { model.area = .help }
        case .inGame:
            heroSecondaryButton("Close the Game") { model.runner.stop() }
        case .preparing, .updating:
            NotifyButton().controlSize(.regular)
        default: EmptyView()
        }
    }

    private func heroSecondaryButton(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)
                .padding(.horizontal, 16)
                .padding(.vertical, 7)
                .background(Color.white.opacity(0.12), in: Capsule(style: .continuous))
                .overlay(Capsule(style: .continuous).strokeBorder(Color.white.opacity(0.20), lineWidth: 1))
        }
        .buttonStyle(.plain)
    }

    private var facts: some View {
        VStack(alignment: .center, spacing: 5) {
            Label(model.controllers.name.map { "\($0) connected" } ?? "Keyboard & mouse (PlayStation / Xbox controllers supported)",
                  systemImage: model.controllers.name == nil ? "keyboard" : "gamecontroller.fill")
            if let run = model.settings.history.first {
                Label("Last played \(run.started.formatted(.relative(presentation: .named)))", systemImage: "clock")
            }
            if let save = model.settings.selectedSaveProfile {
                Label("Save: \(save.name)", systemImage: "folder")
            }
        }
        .font(.system(size: 11.5))
        .foregroundStyle(theme.inkSecondary)
        .multilineTextAlignment(.center)
    }
}

private struct HeroPresetTile: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovering = false
    var preset: Preset

    var body: some View {
        let selected = model.preset == preset
        let best = model.recommended.preset == preset
        let summary = preset.summary(rays: Choices.hasRays(model.choiceContext))
        let here = preset.onThisMac(model.mac)
        let shape = RoundedRectangle(cornerRadius: 12, style: .continuous)

        Button {
            withAnimation(reduceMotion ? nil : .snappy(duration: 0.18)) {
                model.choose(preset)
            }
        } label: {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Image(systemName: preset.symbol)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(selected ? theme.accentSoft : theme.inkSecondary)
                    Text(preset.title)
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)
                    Spacer(minLength: 0)
                    if selected {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 13))
                            .foregroundStyle(theme.accentSoft)
                    } else if best {
                        Text("BEST")
                            .font(.system(size: 9, weight: .bold))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(theme.accent.opacity(0.28), in: Capsule())
                            .foregroundStyle(theme.accentSoft)
                    }
                }
                Text(summary)
                    .font(.system(size: 11.5))
                    .foregroundStyle(theme.inkSecondary)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                if !here.isEmpty && preset != .custom {
                    Text(here)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(theme.inkPrimary.opacity(0.78))
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, minHeight: 82, maxHeight: .infinity, alignment: .topLeading)
            .background(
                selected ? theme.accent.opacity(0.26) : Color.white.opacity(hovering ? 0.10 : 0.05),
                in: shape
            )
            .overlay(
                shape.strokeBorder(
                    selected ? theme.accentSoft.opacity(0.78) : Color.white.opacity(hovering ? 0.18 : 0.09),
                    lineWidth: selected ? 1.4 : 1
                )
            )
            .scaleEffect(hovering && !reduceMotion ? 1.015 : 1.0)
            .animation(reduceMotion ? nil : .snappy(duration: 0.16), value: hovering)
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(preset.title). \(summary) \(here)\(best ? " Best for this Mac." : "")")
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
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
        .frame(maxWidth: 330)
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
