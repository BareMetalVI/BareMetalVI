import SwiftUI

/// Settings, Picture and Sound: every single choice, with what we measured beside it.
struct ChoicesView: View {
    @Environment(AppModel.self) private var model
    /// Counts the returns to the launcher: the player may have installed FSR4Mac meanwhile.
    @State private var returns = 0

    var body: some View {
        // Not offered at all before the version can do it.
        let _ = returns
        let fsr4 = model.picks[.fsr4] == "auto" ? model.fsr4State : nil
        let knowsButtons = model.choiceContext.knownSwitches.contains("BAREMETAL_BUTTON_HINTS")
        let byHand = model.settings.data.switchValues
        Form {
            Section {
                Picker("Picture", selection: Binding(get: { model.preset }, set: { model.choose($0) })) {
                    ForEach(Preset.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                LabeledContent("Your Mac", value: model.mac.text)
            } footer: {
                Text("Best for this Mac: \(model.recommended.preset.title). \(model.recommended.reason)")
            }
            if !byHand.isEmpty {
                Section {
                    LabeledContent {
                        Button("Show") { model.settingsPage = .switches }
                        Button("Clear") { model.settings.data.switchValues = [:] }
                    } label: {
                        Label("Set under Advanced, and wins over the choices here: "
                              + byHand.keys.sorted().map { String($0.dropFirst("BAREMETAL_".count)) }.joined(separator: ", "),
                              systemImage: "wrench.and.screwdriver")
                    }
                }
            }
            ForEach(Choices.table.filter { $0.inPreset && !$0.isToggle && $0.options.contains { $0.fps != nil } }) { ChoiceList(choice: $0) }
            Section {
                if model.knowsFsr4 {
                    ForEach(Choices.table.filter { $0.id == .fsr4 }) { ChoiceRow(choice: $0, line: fsr4?.line) }
                    if let fsr4, fsr4.canRun { Fsr4Help(state: fsr4) }
                }
                ForEach(Choices.table.filter { $0.inPreset && ($0.isToggle || !$0.options.contains { $0.fps != nil }) }) { ChoiceRow(choice: $0) }
            }
            Section("Window and Sound") { ForEach(Choices.table.filter { !$0.inPreset && $0.id != .fsr4 && ($0.id != .buttons || knowsButtons) }) { ChoiceRow(choice: $0) } }
        }
        .formStyle(.grouped)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in returns += 1 }
        .disabled(model.runner.isActive)
        .safeAreaInset(edge: .bottom) {
            Text(model.runner.isActive ? "Close the game to change these." : Choices.measuredOn)
                .font(.callout)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity)
                .padding(8)
                .background(.bar)
        }
    }
}

/// Under the FSR 4 row: how to get the app that it needs, and that the app must stay as it is.
struct Fsr4Help: View {
    var state: Fsr4.State

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if state.offersApp {
                Text("FSR4Mac is an app by others. It is not ours and not included.")
                VStack(alignment: .leading, spacing: 4) {
                    Text("1. Download **FSR4-Installer-v5.3.dmg** from the page that opens.")
                    Text("2. Open it and drag **FSR4Mac** into Applications.")
                    Text("3. Open FSR4Mac once. If macOS blocks it: System Settings > Privacy & Security > Open Anyway.")
                    Text("4. If it offers an update, do not take it. Close it and come back here.")
                }
                Button("Get FSR4Mac \(Fsr4.version)", systemImage: "arrow.up.right.square") { NSWorkspace.shared.open(Fsr4.page) }
                    .help("Opens the page of FSR4Mac \(Fsr4.version) in your browser")
            }
            Label("Don't update FSR4Mac. Only version \(Fsr4.version) works for now.", systemImage: "exclamationmark.triangle")
        }
        .font(.callout)
        .fixedSize(horizontal: false, vertical: true)
    }
}

/// A choice with its options one below the other, so that what each costs can be compared.
struct ChoiceList: View {
    @Environment(AppModel.self) private var model
    var choice: Choice

    var body: some View {
        let current = model.picks[choice.id]
        // Options locked for the same reason share one line.
        let locks = choice.options.reduce(into: [(titles: [String], text: String)]()) { rows, option in
            guard let text = model.blocked(option) else { return }
            let title = String(option.title.prefix { $0 != ":" })
            if let row = rows.firstIndex(where: { $0.text == text }) { rows[row].titles.append(title) } else { rows.append(([title], text)) }
        }
        Section {
            ForEach(choice.options) { option in
                let locked = model.blocked(option) != nil, selected = option.id == current
                Button { model.pick(option.id, for: choice) } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Image(systemName: locked ? "lock.fill" : (selected ? "checkmark.circle.fill" : "circle"))
                            .foregroundStyle(selected && !locked ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                            .frame(width: 18)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(option.title)
                            Text(option.gives).font(.callout).foregroundStyle(.secondary)
                        }
                        Spacer(minLength: 12)
                        if let fps = option.fps { Text(fps).font(.callout).monospacedDigit().foregroundStyle(.secondary) }
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(locked)
                .accessibilityElement(children: .combine)
                .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
            }
        } header: {
            HStack(spacing: 6) {
                Label(choice.title, systemImage: choice.symbol)
                InfoButton(choice: choice)
            }
        } footer: {
            if !locks.isEmpty {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(locks, id: \.text) { Label("\($0.titles.formatted(.list(type: .and))): \($0.text)", systemImage: "lock") }
                }
            }
        }
    }
}

/// A choice in one row: a switch, or a menu.
struct ChoiceRow: View {
    @Environment(AppModel.self) private var model
    var choice: Choice
    /// In place of what the chosen option brings.
    var line: String?

    var body: some View {
        let current = choice.option(model.picks[choice.id])
        // A switch that is off tells what it would bring.
        let shown = choice.isToggle ? choice.options[1] : current
        let locked = choice.isToggle ? model.blocked(choice.options[1]) : nil
        LabeledContent {
            if let fps = shown.fps { Text(fps).font(.callout).monospacedDigit() }
            if choice.isToggle {
                Toggle(choice.title, isOn: Binding(get: { current.id == "on" }, set: { model.pick($0 ? "on" : "off", for: choice) }))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .disabled(locked != nil)
                    .accessibilityHint(locked ?? shown.gives)
            } else {
                Picker(choice.title, selection: Binding(get: { current.id }, set: { model.pick($0, for: choice) })) {
                    ForEach(choice.options) { Text($0.title).tag($0.id).selectionDisabled(model.blocked($0) != nil) }
                }
                .labelsHidden()
                .fixedSize()
            }
        } label: {
            HStack(spacing: 6) {
                Label(choice.title, systemImage: choice.symbol)
                InfoButton(choice: choice)
            }
            if let locked { Label(locked, systemImage: "lock") } else if let text = line ?? (shown.gives.isEmpty ? nil : shown.gives) { Text(text) }
        }
    }
}

/// Opens what there is to know about a choice; nothing when there is nothing more.
struct InfoButton: View {
    var choice: Choice
    @State private var shows = false

    var body: some View {
        if choice.options.contains(where: { $0.more ?? $0.measured != nil }) {
            Button("More about \(choice.title)", systemImage: "info.circle") { shows = true }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .help("What it costs and what we measured")
                .popover(isPresented: $shows, arrowEdge: .trailing) { ChoiceInfo(choice: choice) }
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

/// Main or Beta: switches between them, and fetches and builds the newest one.
struct VersionPicker: View {
    @Environment(AppModel.self) private var model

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
            .foregroundStyle(.secondary)
        }
        .disabled(busy || model.runner.isActive || model.firstRunDemo)
        .accessibilityElement(children: .contain)
    }
}
