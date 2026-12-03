import SwiftUI

struct SavesView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let selected = model.settings.selectedSaveDirectory
        let folder = selected ?? model.settings.dataDirectory
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                SettingsSection("Save Folder", footer: "Play loads and updates saves in this folder.") {
                    Label(selected == nil ? "Usual Save Folder" : "Selected Save Folder", systemImage: "folder")
                    Text(folder.path)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                    HStack {
                        Button("Choose Save Folder…") {
                            if let picked = Panels.chooseFolder(
                                message: "Choose a BareMetalVI data folder containing a save for this game.", start: folder
                            ) {
                                model.selectSaveDirectory(picked)
                            }
                        }
                        if selected != nil {
                            Button("Use Usual Save Folder") { model.useUsualSaveDirectory() }
                        }
                    }
                    .disabled(model.runner.isActive)
                }

                if model.runner.isActive {
                    Text("Stop the current run to change save folders.")
                        .foregroundStyle(.secondary)
                }
                if let message = model.saveMessage {
                    Label(message, systemImage: "exclamationmark.triangle")
                }
            }
            .padding(24)
        }
    }
}
