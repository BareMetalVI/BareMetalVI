import SwiftUI
import UniformTypeIdentifiers

/// The first start: one step on each screen, with one clear button.
struct SetupView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var dropping = false

    var body: some View {
        let step = model.setupStep, button = model.setupButton
        let impossible = model.setup.report?.items.contains { $0.state == .stop } ?? false
        VStack(spacing: 0) {
            ScrollView {
                VStack(spacing: 18) {
                    if step == .welcome {
                        Wordmark(theme: theme, size: 150)
                            .padding(.bottom, 4)
                    } else {
                        Image(systemName: step.symbol)
                            .font(.system(size: 64, weight: .light))
                            .foregroundStyle(.tint)
                            .frame(height: 80)
                            .accessibilityHidden(true)
                    }
                    Text(impossible ? "This Mac cannot play the game" : step.title).font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
                    Text(impossible ? "Here is why." : step.text).font(.title3).foregroundStyle(.secondary)
                    content(step)
                }
                .multilineTextAlignment(.center)
                .frame(maxWidth: 540)
                .padding(.horizontal, 32)
                .padding(.top, 56)
                .padding(.bottom, 24)
                .frame(maxWidth: .infinity)
            }
            Divider()
            HStack(spacing: 16) {
                if step != .welcome, step != .ready, !impossible { Button("Finish Later") { model.leaveSetup() }.controlSize(.large) }
                Spacer()
                Text("Step \(step.rawValue + 1) of \(SetupStep.allCases.count)").foregroundStyle(.secondary)
                if step == .ready { Button("Later") { model.finishSetup() }.controlSize(.extraLarge) }
                Button { model.act(button.act) } label: {
                    Text(button.title).font(.title3.weight(.semibold)).frame(minWidth: 170).padding(.vertical, 3)
                }
                .mainButton(button.act != .pause)
                .disabled(button.act == .wait)
            }
            .padding(20)
        }
        .tint(theme.accent)
        .background(.background)
        .animation(reduceMotion ? nil : .default, value: step)
        .dropDestination(for: URL.self) { urls, _ in
            guard step == .game, let folder = urls.first else { return false }
            Task { await model.selectGameFolder(folder) }
            return true
        } isTargeted: { dropping = $0 }
        .task(id: model.gameFolderChecked?.path) { if model.setupStep != .welcome { await model.checkSetup() } }
        // Back from System Settings or an installer: what was missing may be there now.
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if [.mac, .tools].contains(model.setupStep), model.setup.report != nil { Task { await model.checkSetup() } }
        }
    }

    @ViewBuilder
    private func content(_ step: SetupStep) -> some View {
        switch step {
        case .welcome: EmptyView()
        case .game: game
        case .mac: mac
        case .tools, .prepare: work(step)
        case .ready:
            // An older version prepares the game when it starts: said here, so that nobody waits in the dark.
            if let item = model.setup.report?.items.first(where: { $0.id == "prepare" && $0.value == "at_start" }) {
                Label(item.detail, systemImage: "clock")
            }
            if model.knowsFsr4, model.fsr4State.canRun {
                Text("FSR 4 is optional. You find it later under More Options.").foregroundStyle(.secondary)
            }
        }
    }

    // MARK: Your game

    @ViewBuilder
    private var game: some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        VStack(spacing: 8) {
            Image(systemName: "arrow.down.to.line").font(.title)
            Text("Drop the game folder here")
        }
        .foregroundStyle(dropping ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
        .frame(maxWidth: .infinity, minHeight: 110)
        .background(.quaternary.opacity(dropping ? 1 : 0.4), in: shape)
        .overlay(shape.strokeBorder(dropping ? AnyShapeStyle(.tint) : AnyShapeStyle(.separator), style: StrokeStyle(lineWidth: 1.5, dash: [7, 5])))
        .accessibilityHidden(true)

        if let message = model.gameFolderMessage { Label(message, systemImage: "exclamationmark.triangle.fill") }

        if model.searching {
            ProgressView("Looking in your usual folders").controlSize(.small)
        } else if let found = model.foundGames {
            if found.isEmpty {
                Text("The game is not in your usual folders. Choose its folder yourself.")
            } else {
                Text(found.count == 1 ? "Is this it?" : "Which one is it?").font(.headline)
                ForEach(found, id: \.self) { folder in
                    Button { Task { await model.selectGameFolder(folder) } } label: {
                        Label(folder.path.replacingOccurrences(of: Shell.home.path + "/", with: ""), systemImage: "folder.fill")
                            .lineLimit(1).truncationMode(.middle)
                    }
                    .controlSize(.large)
                }
            }
        } else {
            VStack(spacing: 6) {
                Button("Look for It", systemImage: "magnifyingglass") { Task { await model.searchGame() } }.controlSize(.large)
                Text("Looks in Downloads, Desktop, Documents, Games and connected drives. The Mac may ask you to allow it.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    // MARK: This Mac

    @ViewBuilder
    private var mac: some View {
        let setup = model.setup
        if setup.checking, setup.report == nil {
            ProgressView().controlSize(.large)
        } else if let report = setup.report {
            VStack(alignment: .leading, spacing: 12) {
                ForEach(report.items.filter { ["macos", "chip", "memory", "disk"].contains($0.id) || ($0.state != .ok && SetupStep.of($0) == .mac) }) { SetupRow(item: $0) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            failure
        } else if setup.noAnswer {
            Label("This copy of the launcher is not complete. Download it again and put it in the Applications folder.", systemImage: "exclamationmark.triangle.fill")
        }
    }

    // MARK: Tools and preparation

    @ViewBuilder
    private func work(_ step: SetupStep) -> some View {
        if let report = model.setup.report {
            VStack(alignment: .leading, spacing: 12) {
                ForEach(report.items.filter { item in
                    step == .prepare ? item.action == .prepare : ["tools", "rust", "converter", "version"].contains(item.id) || SetupStep.of(item) == .tools
                }) { SetupRow(item: $0, working: $0.state != .ok && $0.action == model.setup.running) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        if model.setup.running != nil {
            WorkProgress()
            if model.setup.line?.left_s != nil, let detail = model.setup.line?.detail { Text(detail).foregroundStyle(.secondary) }
            NotifyButton().controlSize(.large)
        }
        failure
    }

    @ViewBuilder
    private var failure: some View {
        if let failure = model.setup.failure { Label(failure, systemImage: "exclamationmark.triangle.fill") }
        if model.setup.problem != nil { Button("Why It Stopped…") { model.showingFailure = true } }
    }
}

struct SetupRow: View {
    var item: SetupItem
    /// Its step runs now.
    var working = false

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Image(systemName: item.state == .ok ? "checkmark.circle.fill" : (item.state == .stop ? "xmark.octagon.fill" : working ? "arrow.triangle.2.circlepath.circle.fill" : "circle.dotted"))
                .foregroundStyle(item.state == .ok ? AnyShapeStyle(.green) : (item.state == .stop ? AnyShapeStyle(.red) : AnyShapeStyle(.tint)))
                .accessibilityLabel(item.state == .ok ? "Ready" : (item.state == .stop ? "Not possible" : working ? "Under way" : "Still to do"))
            VStack(alignment: .leading, spacing: 2) {
                Text(item.title).fontWeight(.medium)
                Text(working ? "This is being done now." : item.detail).foregroundStyle(.secondary)
            }
        }
        .multilineTextAlignment(.leading)
        .accessibilityElement(children: .combine)
    }
}
