import SwiftUI

/// The saves: copy them, put a copy back, or play with other ones.
struct SavesPage: View {
    @Environment(AppModel.self) private var model
    @State private var chosen: SaveBackup?

    var body: some View {
        Form {
            Section {
                LabeledContent {
                    Button("Back Up Now") { model.backUpSaves() }
                } label: {
                    Label("Back up your saves", systemImage: "square.and.arrow.down").font(.headline)
                    Text("Makes a copy of everything you have reached in the game. It stays on this Mac.")
                }
                .padding(.vertical, 4)
                if let message = model.backupMessage { Label(message, systemImage: "info.circle") }
                if model.runner.isActive { Label("Close the game first.", systemImage: "pause.circle") }
            }
            Section("Your backups") {
                if model.backups.isEmpty { Text("No backup yet.").foregroundStyle(.secondary) }
                ForEach(model.backups) { backup in
                    LabeledContent {
                        Button("Show", systemImage: "folder") { Panels.reveal(backup.folder) }.labelStyle(.iconOnly).help("Show in Finder")
                        Button("Restore…") { chosen = backup }.disabled(model.runner.isActive)
                    } label: {
                        Text(backup.date.shortText)
                        if backup.beforeRestore { Text("Made by itself before a restore") }
                    }
                }
            }
            Section("Which save you play") {
                LabeledContent {
                    Button("Change…") { model.openSaves() }.disabled(model.runner.isActive || model.settings.gameFolder == nil)
                } label: {
                    Label(model.settings.selectedSaveProfile?.name ?? "Your usual saves", systemImage: "folder").font(.headline)
                    Text("You can add a save from another place and play with it.")
                }
                .padding(.vertical, 4)
            }
        }
        .formStyle(.grouped)
        .onAppear { model.loadBackups() }
        .onChange(of: model.runner.isActive) { model.backupMessage = nil }
        .alert("Go back to this backup?", isPresented: Binding(get: { chosen != nil }, set: { if !$0 { chosen = nil } }), presenting: chosen) { backup in
            Button("Cancel", role: .cancel) {}
            Button("Restore") { model.restore(backup) }
        } message: { backup in
            Text("You play on from \(backup.date.shortText). Your saves of now are backed up first, so nothing is lost.")
        }
    }
}

struct SavesView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @FocusState private var nameFocused: Bool
    @State private var pendingFolder: URL?
    @State private var name = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(pendingFolder == nil ? "Which save do you want to play?" : "Add Save")
                .font(.title2.weight(.semibold))

            if let folder = pendingFolder {
                TextField("Save Name", text: $name, prompt: Text("e.g. House"))
                    .focused($nameFocused)
                    .onAppear { nameFocused = true }
                folderPath(folder)
            } else {
                Text(model.runner.isActive ? "Close the game to change the save." :
                        "Choose the save you want to play with.")
                    .foregroundStyle(.secondary)
                List {
                    row("Your usual saves", folder: model.settings.dataDirectory, profile: nil)
                    ForEach(model.settings.data.saveProfiles) { profile in
                        row(profile.name, folder: profile.folder, profile: profile)
                    }
                }
                .listStyle(.inset)
                .frame(minHeight: 160, idealHeight: 244)
                .disabled(model.runner.isActive)
            }

            if let message = model.saveMessage {
                Label(message, systemImage: "exclamationmark.triangle")
            }

            HStack {
                if let folder = pendingFolder {
                    Spacer()
                    Button("Cancel", role: .cancel) { clearDraft() }
                        .keyboardShortcut(.cancelAction)
                    Button("Add Save") {
                        if model.addSave(name: name, folder: folder) { clearDraft() }
                    }
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .disabled(model.runner.isActive || name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                } else {
                    Button("Add Save…", systemImage: "plus") { chooseFolder() }
                        .disabled(model.runner.isActive)
                    Spacer()
                    Button("Done") { dismiss() }
                        .keyboardShortcut(.cancelAction)
                        .buttonStyle(.borderedProminent)
                }
            }
        }
        .padding(24)
        .frame(width: 520)
    }

    private func row(_ title: String, folder: URL, profile: SaveProfile?) -> some View {
        let selected = profile?.id == model.settings.selectedSaveProfile?.id
        return Button {
            model.selectSave(profile)
        } label: {
            HStack(spacing: 12) {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.body.weight(.medium))
                    folderPath(folder)
                }
                Spacer(minLength: 0)
            }
            .padding(.vertical, 4)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private func folderPath(_ folder: URL) -> some View {
        Text(folder.path)
            .font(.caption.monospaced())
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .truncationMode(.middle)
            .help(folder.path)
    }

    private func chooseFolder() {
        guard let picked = Panels.chooseFolder(
            message: "Choose an extracted SARC save folder or a BareMetalVI data folder containing saves.",
            start: model.settings.selectedSaveProfile?.folder ?? model.settings.dataDirectory
        ) else { return }
        model.saveMessage = nil
        name = picked.lastPathComponent
        pendingFolder = picked
    }

    private func clearDraft() {
        pendingFolder = nil
        name = ""
        model.saveMessage = nil
    }
}
