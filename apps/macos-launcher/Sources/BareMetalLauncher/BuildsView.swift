import SwiftUI

struct BuildsView: View {
    @Environment(AppModel.self) private var model
    @State private var sourceKind = SourceKind.branch
    @State private var selection: String?
    @State private var query = ""
    @State private var showAllWorktrees = false

    enum SourceKind: String, CaseIterable, Identifiable {
        case branch = "Branch", pullRequest = "Pull request", worktree = "Local worktree"
        var id: String { rawValue }
    }

    var body: some View {
        @Bindable var settings = model.settings
        let store = model.builds
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                SettingsSection("Source") {
                    if model.needsRepository {
                        RepositorySetupView()
                    } else {
                        PathRow(
                            title: "Repository",
                            symbol: "folder.badge.gearshape",
                            path: settings.repository?.path,
                            placeholder: "No repository selected",
                            choose: { Task { await model.chooseRepository() } }
                        )
                        .disabled(!model.canChangeRepository)
                        if let message = model.repositoryMessage {
                            Text(message).font(.caption).foregroundStyle(.orange)
                        }
                    }
                    Hairline()
                    PathRow(
                        title: "New worktrees go to",
                        symbol: "square.stack.3d.down.right",
                        path: settings.worktreeRoot.path,
                        placeholder: "",
                        choose: {
                            if let url = Panels.chooseFolder(message: "Choose where branch and pull request worktrees are made.") {
                                settings.data.worktreeRoot = url.path
                            }
                        }
                    )
                    if let message = store.message {
                        Hairline()
                        Label(message, systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }

                SettingsSection("Build a checkout") {
                    HStack(spacing: 10) {
                        Picker("Source", selection: $sourceKind) {
                            ForEach(SourceKind.allCases) { Text($0.rawValue).tag($0) }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .fixedSize()
                        Spacer()
                        Button("Refresh", systemImage: "arrow.clockwise") { Task { await reload(force: true) } }
                            .disabled(store.loading)
                    }

                    TextField("Filter by name, number, or author", text: $query)
                        .textFieldStyle(.roundedBorder)

                    sourceList
                        .scrollContentBackground(.hidden)
                        .frame(height: 172)

                    HStack(spacing: 12) {
                        Stepper("Jobs: \(settings.data.buildJobs)", value: $settings.data.buildJobs, in: 1...12)
                            .monospacedDigit()
                            .help("cargo -j; builds run under nice -n 15")
                        Spacer()
                        if store.job != nil {
                            Button("Cancel", role: .cancel) { store.cancel() }
                        }
                        Button(sourceKind == .worktree ? "Build" : "Fetch and build", systemImage: "hammer.fill") { startBuild() }
                            .buttonStyle(.borderedProminent)
                            .disabled(store.job != nil || store.loading || currentSource == nil)
                    }

                    Text("A build first lifts the title (about 40 minutes the first time), then builds the native arm64 host. Builds with the same lift inputs share one lift.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)

                    if store.job != nil || !store.jobLog.isEmpty {
                        Hairline()
                        progress
                    }
                }
                .disabled(model.needsRepository || model.cloningRepository)

                SettingsSection("Builds on this Mac", padding: 0) {
                    Toggle("Also show unbuilt worktrees", isOn: $showAllWorktrees)
                        .font(.caption)
                        .toggleStyle(.checkbox)
                } content: {
                    buildTable
                }
            }
            .padding(22)
        }
        .task(id: model.settings.repository) {
            selection = nil
            await reload()
        }
        .onChange(of: sourceKind) { selection = nil; Task { await reload() } }
    }

    private func reload(force: Bool = false) async {
        guard let repository = model.settings.usableRepository else { return }
        switch sourceKind {
        case .branch:
            if force || model.builds.branches.isEmpty { await model.builds.loadBranches(repository: repository) }
        case .pullRequest: await model.builds.loadPullRequests(repository: repository)
        case .worktree: await model.refreshBuilds()
        }
    }

    private var currentSource: BuildSource? {
        guard let selection else { return nil }
        switch sourceKind {
        case .branch: return .branch(selection)
        case .pullRequest: return Int(selection).map { .pullRequest($0) }
        case .worktree: return .worktree(URL(fileURLWithPath: selection))
        }
    }

    private func startBuild() {
        let settings = model.settings
        guard model.canChangeRepository,
              let source = currentSource, let repository = settings.usableRepository else { return }
        model.builds.build(
            source,
            repository: repository,
            worktreeRoot: settings.worktreeRoot,
            gameFolder: settings.gameFolder,
            jobs: settings.data.buildJobs
        ) {
            model.loadSwitches()
        }
    }

    @ViewBuilder
    private var sourceList: some View {
        let store = model.builds
        switch sourceKind {
        case .branch:
            ThemedList(
                items: store.branches.filter { query.isEmpty || $0.name.localizedCaseInsensitiveContains(query) || $0.subject.localizedCaseInsensitiveContains(query) },
                selection: $selection,
                bordered: true
            ) { branch in
                SourceRow(title: branch.name, detail: branch.subject, trailing: branch.date)
            }
            .overlay { if store.loading && store.branches.isEmpty { ProgressView().controlSize(.small) } }
        case .pullRequest:
            ThemedList(
                items: store.pullRequests.filter { query.isEmpty || $0.title.localizedCaseInsensitiveContains(query) || "\($0.number)".contains(query) || $0.author.login.localizedCaseInsensitiveContains(query) },
                selection: Binding(get: { selection.flatMap(Int.init) }, set: { selection = $0.map(String.init) }),
                bordered: true
            ) { pr in
                SourceRow(
                    title: "#\(pr.number) \(pr.title)",
                    detail: "\(pr.author.login)   \(pr.headRefName)",
                    badge: pr.isDraft ? "Draft" : nil,
                    trailing: String(pr.updatedAt.prefix(10))
                )
            }
            .overlay { if store.loading && store.pullRequests.isEmpty { ProgressView().controlSize(.small) } }
        case .worktree:
            ThemedList(
                items: store.builds.filter { query.isEmpty || $0.label.localizedCaseInsensitiveContains(query) || $0.subject.localizedCaseInsensitiveContains(query) },
                selection: $selection,
                bordered: true
            ) { build in
                SourceRow(
                    title: build.label,
                    detail: build.subject,
                    badge: build.commit,
                    trailing: build.isBuilt ? "Built" : ""
                )
            }
        }
    }

    private var progress: some View {
        let store = model.builds
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                if store.job != nil { ProgressView().controlSize(.small) }
                Text(store.job ?? store.jobStep).font(.system(size: 13, weight: .medium))
                Spacer()
                if store.job != nil, let started = store.jobStarted {
                    TimelineView(.periodic(from: .now, by: 1)) { context in
                        Text(GeneralView.elapsed(from: started, to: context.date))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                    }
                }
                if store.compiled > 0 {
                    Text("\(store.compiled) crates compiled")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
            }
            if store.job != nil {
                Text(store.jobStep).font(.caption).foregroundStyle(.secondary)
                if store.expectedCrates > 0, store.compiled > 0 {
                    ProgressView(value: min(Double(store.compiled) / Double(store.expectedCrates), 0.99))
                        .help("Approximate: crates compiled against the crates in Cargo.lock")
                }
            } else if store.jobFailed {
                Label(store.jobStep, systemImage: "xmark.octagon.fill").foregroundStyle(.red).font(.caption)
            }
            LogView(lines: store.jobLog, minHeight: 240, maxHeight: 240, followsLatest: true)
        }
    }

    private var buildTable: some View {
        let rows = showAllWorktrees ? model.builds.builds : model.builds.builtBuilds
        return Table(rows) {
            TableColumn("Checkout") { build in
                VStack(alignment: .leading, spacing: 2) {
                    Text(build.label).font(.system(size: 12.5, weight: .medium)).lineLimit(1)
                    Text(build.subject).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            .width(min: 220, ideal: 320)
            TableColumn("Commit") { build in
                MonoBadge(text: build.commit)
            }
            .width(82)
            TableColumn("Built") { build in
                Text(build.lastBuilt?.shortText ?? "–").font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
            .width(min: 110, ideal: 130)
            TableColumn("Ready") { build in BuildBadges(build: build) }
                .width(min: 112, ideal: 124)
            TableColumn("") { build in
                HStack(spacing: 6) {
                    Button("Use", systemImage: "checkmark.circle") {
                        model.settings.data.selectedBuild = build.id
                        model.settingsPage = nil
                    }
                    .labelStyle(.iconOnly)
                    .help("Use this build")
                    .disabled(!build.isBuilt)
                    Button("Show", systemImage: "folder") { Panels.reveal(build.path) }
                        .labelStyle(.iconOnly)
                        .help("Show in Finder")
                }
                .buttonStyle(.borderless)
            }
            .width(56)
        }
        .scrollContentBackground(.hidden)
        .frame(minHeight: 220)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }
}

struct SourceRow: View {
    var title: String
    var detail: String
    var badge: String? = nil
    var trailing: String

    var body: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(.system(size: 12.5, weight: .medium))
                        .lineLimit(1)
                    if let badge {
                        MonoBadge(text: badge)
                    }
                }
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 8)
            if !trailing.isEmpty {
                Text(trailing)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
            }
        }
    }
}

struct RepositorySetupView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(Repository.problem(at: model.settings.repository) ?? "Repository")
                .font(.callout)
            HStack(spacing: 10) {
                Button("Choose your BareMetalVI clone…", systemImage: "folder") {
                    Task { await model.chooseRepository() }
                }
                Button("Clone it", systemImage: "arrow.down.circle") {
                    Task { await model.cloneRepository() }
                }
                if model.cloningRepository {
                    ProgressView().controlSize(.small)
                    Text("Cloning to ~/BareMetalVI…").font(.caption)
                }
            }
            .disabled(!model.canChangeRepository)
            if let message = model.repositoryMessage {
                Text(message).font(.caption).foregroundStyle(.orange)
            }
        }
    }
}
