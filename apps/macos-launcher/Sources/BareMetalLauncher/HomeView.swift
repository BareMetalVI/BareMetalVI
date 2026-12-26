import Charts
import SwiftUI

/// The main screen: Play and the Mac on the left; on the right the choices, or the run.
struct HomeView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.colorScheme) private var colorScheme
    @State private var side: Side

    enum Side: String, CaseIterable, Identifiable {
        case choices = "Settings for the next start", run = "This run"
        var id: String { rawValue }
    }

    init(side: Side = .choices) { _side = State(initialValue: side) }

    var body: some View {
        HStack(spacing: 0) {
            stage.frame(width: 372)
            VStack(spacing: 0) {
                toolbar
                Hairline()
                Group {
                    if side == .run && model.runner.state != .idle { RunPanel() } else { ChoicesPanel() }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .background(colorScheme == .dark ? theme.sheetDark : Color(nsColor: .windowBackgroundColor))
            .disabled(model.needsGameFolder)
            .opacity(model.needsGameFolder ? 0.5 : 1)
        }
        .ignoresSafeArea()
        .onChange(of: model.runner.state) { _, state in
            if state == .starting { side = .run }
        }
    }

    private var toolbar: some View {
        HStack(spacing: 8) {
            if model.runner.state != .idle {
                Picker("Show", selection: $side) { ForEach(Side.allCases) { Text($0.rawValue).tag($0) } }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .fixedSize()
            }
            Spacer()
            Button("Runs", systemImage: "clock.arrow.circlepath") { model.settingsPage = .runs }
            Button("Saves", systemImage: "folder") { model.openSaves() }
            Button("Settings", systemImage: "gearshape") { model.settingsPage = .general }
        }
        .padding(.horizontal, 20)
        .frame(height: 52)
    }

    /// Always dark: the art of the player's own copy, or the theme's gradient, lies behind it.
    private var stage: some View {
        VStack(alignment: .leading, spacing: 0) {
            Spacer(minLength: 40)
            if let name = model.art.displayName {
                HStack(spacing: 8) {
                    if let logo = model.art.logo {
                        Image(nsImage: logo).resizable().aspectRatio(contentMode: .fit).frame(width: 20, height: 20)
                            .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
                            .accessibilityHidden(true)
                    }
                    Text(name).font(.system(size: 13, weight: .medium)).lineLimit(1)
                }
                .padding(.bottom, 8)
                .help("Read from your game folder")
            }
            Wordmark(theme: theme, size: 46)

            VStack(alignment: .leading, spacing: 6) {
                Label(model.mac.text, systemImage: "desktopcomputer")
                if let build = model.selectedBuild {
                    Label("\(build.label), \(build.commit)", systemImage: "hammer").lineLimit(1).truncationMode(.middle)
                } else if model.builds.loading {
                    Label("Looking for builds…", systemImage: "hammer")
                }
            }
            .font(.system(size: 12.5))
            .foregroundStyle(theme.inkSecondary)
            .padding(.top, 12)

            VersionPicker().padding(.top, 16)

            PlayButton().padding(.top, 18)

            Group {
                if model.needsGameFolder {
                    if let message = model.gameFolderMessage { notice(message) } else {
                        Text("Choose the folder of your own copy first.")
                    }
                } else if model.runner.state != .idle {
                    status
                } else if let problem = model.launchProblem {
                    notice(problem.text)
                    if let page = problem.page {
                        Button("Open \(page.title)") { model.settingsPage = page }.controlSize(.small)
                    }
                } else if let start = model.longStart {
                    Text(start.translate ? "The next start takes about an hour, once for this size. Play tells you what happens before it begins."
                                         : "The next start can take 10 minutes or more. Play tells you what happens before it begins.")
                }
            }
            .font(.system(size: 12.5))
            .foregroundStyle(theme.inkPrimary.opacity(0.9))
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, minHeight: 56, alignment: .topLeading)
            .padding(.top, 14)
        }
        .foregroundStyle(theme.inkPrimary)
        .padding(.horizontal, 28)
        .padding(.bottom, 26)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .background { SceneBackground(theme: theme, art: model.art.background) }
        .clipped()
        .environment(\.colorScheme, .dark)
    }

    private func notice(_ text: String) -> some View {
        Label(text, systemImage: "exclamationmark.triangle.fill").padding(.bottom, 6)
    }

    private var status: some View {
        let runner = model.runner
        return VStack(alignment: .leading, spacing: 4) {
            Text(runner.stageTitle).fontWeight(.semibold)
            if let fps = runner.fpsText, runner.isActive { Text(fps).monospacedDigit() }
            RunClock()
        }
        .accessibilityElement(children: .combine)
    }
}

/// Main or Beta: switches between them, and fetches and builds the newest one.
struct VersionPicker: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme

    var body: some View {
        let store = model.builds
        let busy = store.job != nil
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 10) {
                Picker("Version", selection: Binding(
                    get: { model.gettingChannel ?? model.channel },
                    set: { if let channel = $0 { model.use(channel) } }
                )) {
                    ForEach(Channel.allCases) { Text($0.title).tag(Channel?.some($0)) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                .help("Which version Play starts. One that is not on this Mac yet is fetched and built first, in a few minutes.")
                if let channel = model.channel, !busy {
                    Button("Get the newest", systemImage: "arrow.down.circle") { model.getNewest(channel) }
                        .controlSize(.small)
                        .help("Fetches the newest \(channel.title) and builds it, in a few minutes. Play waits until it is done.")
                }
            }
            HStack(spacing: 7) {
                if busy { ProgressView().controlSize(.mini) }
                Text(busy ? "\(store.job ?? ""): \(store.jobStep)\(store.compiled > 0 ? ", \(store.compiled) of about \(store.expectedCrates) parts" : "")"
                     : store.jobFailed ? store.jobProblem ?? "That did not work. Settings, Builds shows why."
                     : model.channel?.gives ?? (model.selectedBuild == nil ? "Choose one: it is fetched and built in a few minutes." : "Your own build is chosen."))
                    .fixedSize(horizontal: false, vertical: true)
            }
            .font(.system(size: 12))
            .foregroundStyle(theme.inkSecondary)
        }
        .disabled(busy || model.runner.isActive || model.firstRunDemo)
        .accessibilityElement(children: .contain)
    }
}

/// Minutes since the start, or the length of the finished run.
struct RunClock: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let runner = model.runner
        TimelineView(.periodic(from: .now, by: 1)) { context in
            Text(GeneralView.elapsed(from: runner.started, to: runner.isActive ? context.date : (runner.record?.ended ?? context.date)))
                .monospacedDigit()
                .foregroundStyle(.secondary)
        }
    }
}

struct PlayButton: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @State private var hover = false

    var body: some View {
        let runner = model.runner
        let active = runner.isActive
        let stopping = runner.state == .stopping
        let selecting = !active && model.needsGameFolder
        let checking = selecting && (model.isCheckingSelection ||
            (model.settings.data.gameFolder != nil && model.gameFolderReady == nil))
        let blocked = checking || (!active && !selecting && model.launchProblem != nil)
        let ink: Color = active ? .white : theme.playInk

        Button {
            if active { runner.stop() }
            else if selecting { model.chooseGameFolder() }
            else { model.play() }
        } label: {
            HStack(spacing: 10) {
                if stopping || checking {
                    ProgressView().controlSize(.small).tint(ink)
                } else {
                    Image(systemName: active ? "stop.fill" : (selecting ? "folder.badge.plus" : "play.fill"))
                        .font(.system(size: 13.5, weight: .semibold))
                }
                Text(selecting ? "Select Game Folder…" : (stopping ? "Stopping…" : (active ? "Stop" : "Play")))
                    .font(.system(size: 15.5, weight: .semibold))
                Spacer(minLength: 8)
                if !stopping && !checking {
                    Text("⌘↩")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(ink.opacity(0.7))
                        .accessibilityHidden(true)
                }
            }
            .padding(.horizontal, 16)
            .frame(maxWidth: .infinity)
            .frame(height: 46)
        }
        .buttonStyle(LaunchButtonStyle(
            top: active ? theme.stopTop : theme.playTop,
            bottom: active ? theme.stopBottom : theme.playBottom,
            ink: ink,
            hovering: hover && !blocked
        ))
        .onHover { hover = $0 }
        .keyboardShortcut(.return, modifiers: [.command])
        .disabled(stopping || blocked)
        .opacity(blocked ? 0.45 : 1)
        .help(active ? "Ends the game cleanly: the graphics chip finishes its work first."
            : (selecting ? "Choose your game folder" : "Start with the choices on the right"))
    }
}

// MARK: - The choices

struct ChoicesPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let recommended = model.recommended
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Speed or quality?").font(.system(size: 20, weight: .semibold)).accessibilityAddTraits(.isHeader)
                    HStack(spacing: 10) { ForEach(Preset.allCases) { PresetCard(preset: $0) } }
                        .fixedSize(horizontal: false, vertical: true)
                    Text("Recommended for this Mac: \(recommended.preset.title). \(recommended.reason)")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                let byHand = model.settings.data.switchValues
                if !byHand.isEmpty {
                    HStack(alignment: .firstTextBaseline) {
                        Label("Set on the Switches page, and wins over the choices below: "
                              + byHand.keys.sorted().map { String($0.dropFirst("BAREMETAL_".count)) }.joined(separator: ", "),
                              systemImage: "switch.2")
                            .lineLimit(3)
                        Spacer()
                        Button("Show") { model.settingsPage = .switches }
                        Button("Clear") { model.settings.data.switchValues = [:] }
                    }
                    .font(.callout)
                }

                SettingsSection("Speed and quality", padding: 0) { rows(Choices.table.filter(\.inPreset)) }
                SettingsSection("Window and sound", padding: 0) { rows(Choices.table.filter { !$0.inPreset }) }

                Text("Every number is measured, on the Mac named beside it. Yours will differ."
                     + (model.mac.memoryGB < 24 ? " Below 24 GB the game also starts with settings that need less memory." : ""))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(20)
        }
        .disabled(model.runner.isActive)
    }

    private func rows(_ choices: [Choice]) -> some View {
        VStack(spacing: 0) {
            ForEach(choices) { choice in
                if choice.id != choices.first?.id { Hairline() }
                ChoiceRow(choice: choice)
            }
        }
    }
}

struct PresetCard: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.colorScheme) private var colorScheme
    var preset: Preset

    var body: some View {
        let selected = model.preset == preset
        let summary = preset.summary(rays: Choices.hasRays(model.choiceContext))
        let measured = preset.measured(on: model.mac)
        let tint = colorScheme == .dark ? theme.accentSoft : theme.accent
        let shape = RoundedRectangle(cornerRadius: 10, style: .continuous)
        Button { model.choose(preset) } label: {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Image(systemName: preset.symbol).foregroundStyle(selected ? tint : .secondary)
                    Text(preset.title).fontWeight(.semibold)
                    Spacer(minLength: 0)
                    if selected { Image(systemName: "checkmark.circle.fill").foregroundStyle(tint) }
                }
                .font(.system(size: 14))
                Text(summary)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                if let measured {
                    Text(measured).font(.system(size: 11.5, weight: .medium)).fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(selected ? theme.accent.opacity(colorScheme == .dark ? 0.18 : 0.10) : Color.primary.opacity(0.04), in: shape)
            .overlay(shape.strokeBorder(selected ? tint : Color.primary.opacity(0.10), lineWidth: selected ? 1.5 : 1))
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(preset.title). \(summary) \(measured ?? "")")
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

struct ChoiceRow: View {
    @Environment(AppModel.self) private var model
    var choice: Choice
    @State private var showsInfo = false

    var body: some View {
        let current = choice.option(model.picks[choice.id])
        // A switch that is off tells what it would bring.
        let shown = choice.isToggle ? choice.options[1] : current
        let reasons = choice.options.compactMap { option in model.blocked(option).map { (option, $0) } }
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: choice.symbol)
                .font(.system(size: 14))
                .foregroundStyle(.secondary)
                .frame(width: 20, height: 20)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(choice.title).font(.system(size: 13, weight: .medium))
                    if choice.options.contains(where: { $0.more ?? $0.measured != nil }) {
                        Button("More about \(choice.title)", systemImage: "info.circle") { showsInfo = true }
                            .labelStyle(.iconOnly)
                            .buttonStyle(.borderless)
                            .foregroundStyle(.secondary)
                            .help("What it costs and what we measured")
                            .popover(isPresented: $showsInfo, arrowEdge: .trailing) { ChoiceInfo(choice: choice) }
                    }
                }
                if !shown.gives.isEmpty {
                    Text(shown.gives).font(.system(size: 12)).foregroundStyle(.secondary)
                }
                ForEach(reasons, id: \.0.id) { option, reason in
                    Label(choice.isToggle ? reason : "\(option.title.prefix { $0 != ":" }): \(reason)", systemImage: "lock")
                        .font(.system(size: 11.5))
                }
            }
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            control(current)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    @ViewBuilder
    private func control(_ current: ChoiceOption) -> some View {
        let selection = Binding(get: { current.id }, set: { model.pick($0, for: choice) })
        if choice.isToggle {
            Toggle(choice.title, isOn: Binding(get: { current.id == "on" }, set: { model.pick($0 ? "on" : "off", for: choice) }))
                .toggleStyle(.switch)
                .labelsHidden()
                .disabled(model.blocked(choice.options[1]) != nil)
                .accessibilityHint(model.blocked(choice.options[1]) ?? choice.options[1].gives)
        } else {
            Picker(choice.title, selection: selection) {
                ForEach(choice.options) { option in
                    Text(option.title).tag(option.id).selectionDisabled(model.blocked(option) != nil)
                }
            }
            .labelsHidden()
            .fixedSize()
        }
    }
}

/// Behind the info button of a choice: every option, with what we know and measured about it.
struct ChoiceInfo: View {
    var choice: Choice

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(choice.options) { option in
                VStack(alignment: .leading, spacing: 3) {
                    Text(option.title).fontWeight(.semibold)
                    Text([option.gives, option.more].compactMap { $0 }.joined(separator: " "))
                    if let measured = option.measured {
                        Label(measured, systemImage: "stopwatch").foregroundStyle(.secondary)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        }
        .font(.system(size: 12))
        .fixedSize(horizontal: false, vertical: true)
        .padding(16)
        .frame(width: 380, alignment: .leading)
    }
}

// MARK: - Before a long start

struct LongStartView: View {
    var start: LongStart
    var go: () -> Void
    var cancel: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("This start takes long").font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
            Text("It is work that is done once. The next starts are short.")
            VStack(alignment: .leading, spacing: 14) {
                if start.translate {
                    step("1.circle", "The game's code is translated", "About 40 minutes, once for each size you choose. No window yet; you can go on using the Mac.")
                }
                if start.shaders {
                    step(start.translate ? "2.circle" : "1.circle", "The shaders are made",
                         "10 minutes or more, longer on a smaller or busy Mac. The window is dark, with no more than a progress line.")
                    step(start.translate ? "3.circle" : "2.circle", "The world appears",
                         "The game may freeze again and again at first. On our M5 Pro that took about three minutes.")
                }
            }
            Label("Do not quit: it has not hung. Close other programs and leave it running. If you must stop, use Stop here; the next start goes on from there.",
                  systemImage: "hand.raised")
                .fontWeight(.medium)
            HStack {
                Spacer()
                Button("Not now", role: .cancel, action: cancel).keyboardShortcut(.cancelAction)
                Button("Start", action: go).keyboardShortcut(.defaultAction).buttonStyle(.borderedProminent)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(24)
        .frame(width: 500)
    }

    private func step(_ symbol: String, _ title: String, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: symbol).foregroundStyle(.secondary).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).fontWeight(.medium)
                Text(text).foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

// MARK: - The run

struct RunPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            if model.runner.isActive { live } else { ResultsPanel() }
        }
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    @ViewBuilder
    private var live: some View {
        let runner = model.runner
        let progress = runner.progress
        VStack(alignment: .leading, spacing: 9) {
            ForEach(RunProgress.Stage.allCases, id: \.self) { stage in
                let done = stage < progress.stage
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: done ? "checkmark.circle.fill" : (stage == progress.stage ? "circle.dotted.circle" : "circle"))
                        .foregroundStyle(done ? Color.green : .secondary)
                        .accessibilityLabel(done ? "Done" : (stage == progress.stage ? "Now" : "To come"))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(stage.title).fontWeight(stage == progress.stage ? .semibold : .regular)
                            .foregroundStyle(stage > progress.stage ? .secondary : .primary)
                        if stage == progress.stage, !progress.detail.isEmpty {
                            Text(progress.detail).font(.callout).foregroundStyle(.secondary)
                        }
                    }
                }
                .accessibilityElement(children: .combine)
            }
            TimelineView(.periodic(from: .now, by: 2)) { context in
                if let last = runner.lastPictures, context.date.timeIntervalSince(last) > 20 {
                    Label("No new frame for \(Int(context.date.timeIntervalSince(last))) s. The first time this is normal: shaders are being made. Do not quit.",
                          systemImage: "hourglass")
                }
            }
        }
        // Not fixedSize: outside a scroll view that makes the window's smallest height thousands of points.
        .layoutPriority(1)

        HStack(spacing: 32) {
            Metric(title: "Real fps", value: progress.realFPS.map { String(format: "%.1f", $0) } ?? "–")
            Metric(title: progress.generates ? "Shown fps, with generated frames" : "Shown fps",
                   value: progress.shownFPS.map { String(format: "%.1f", $0) } ?? "–")
        }

        if progress.samples.count > 1 {
            Chart(progress.samples) { sample in
                LineMark(x: .value("Seconds", sample.seconds), y: .value("Real fps", sample.fps)).interpolationMethod(.monotone)
            }
            .chartXAxisLabel("Seconds since the first frame")
            .chartYAxisLabel("Real fps")
            .frame(height: 150)
        }
        LogView(lines: runner.logTail.isEmpty ? runner.output : runner.logTail, minHeight: 80)
    }
}

/// After the run: how it went in short, and the tester report.
struct ResultsPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let runner = model.runner
        let rows = RunProgress.inShort(runner.summary)
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                if case .finished(let code) = runner.state {
                    let good = runner.endedWell(code)
                    Label(good ? "The run is over" : "The run ended with a fault (code \(code))",
                          systemImage: good ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(good ? Color.primary : .orange)
                }

                if let log = runner.logURL, let record = runner.record {
                    SettingsSection("How it went, in short", footer: "Times in minutes count from the start. A frame time of 50 ms is 20 real fps.") {
                        if runner.summary.isEmpty {
                            HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Reading the log…") }
                        } else if rows.isEmpty {
                            LogView(lines: runner.summary.components(separatedBy: "\n"))
                        } else {
                            Grid(alignment: .topLeading, horizontalSpacing: 16, verticalSpacing: 8) {
                                ForEach(rows, id: \.name) { row in
                                    GridRow {
                                        Text(row.name.prefix(1).uppercased() + row.name.dropFirst()).foregroundStyle(.secondary)
                                        Text(row.value).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                                    }
                                }
                            }
                        }
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 10) {
                            Button("Make a tester report", systemImage: "doc.on.clipboard") {
                                Task {
                                    await runner.copyTesterReport(log: log, checkout: URL(fileURLWithPath: record.buildPath), switches: record.switches)
                                }
                            }
                            .buttonStyle(.borderedProminent)
                            Button("Show the log", systemImage: "doc.text.magnifyingglass") { Panels.reveal(log) }
                        }
                        Text(runner.reportMessage ?? "Takes your user and computer name out of the log and copies the text for the report form. Nothing is sent.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                } else {
                    // The script stopped before the title began: its last lines say why.
                    Text("The game did not start. The start script said:")
                    LogView(lines: runner.output)
                }

                if !runner.screenshots.isEmpty {
                    SettingsSection("Screenshots") { ScreenshotStrip(urls: runner.screenshots) }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
