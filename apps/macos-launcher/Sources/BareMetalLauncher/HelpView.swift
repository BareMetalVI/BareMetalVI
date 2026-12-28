import SwiftUI
import UniformTypeIdentifiers

/// A button for each trouble, and a log to give to somebody who helps.
struct HelpView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openURL) private var openURL
    @State private var log: String?
    @State private var collecting = false

    var body: some View {
        Form {
            Section("What is wrong?") {
                ForEach(Trouble.allCases) { trouble in
                    LabeledContent {
                        fix(trouble)
                    } label: {
                        Label(trouble.title, systemImage: trouble.symbol).font(.headline)
                        Text(trouble.text)
                    }
                    .padding(.vertical, 4)
                }
            }
            Section("Ask somebody") {
                LabeledContent {
                    if collecting { ProgressView().controlSize(.small) }
                    Button("Get Help…") {
                        collecting = true
                        Task {
                            log = await model.helpLog()
                            collecting = false
                        }
                    }
                    .disabled(collecting)
                } label: {
                    Label("Make a file for somebody who helps you", systemImage: "doc.text").font(.headline)
                    Text("You see what is in it first. Your name and the name of your Mac are taken out. Nothing is sent by itself.")
                }
                .padding(.vertical, 4)
                LabeledContent {
                    Button("Open Page") { openURL(URL(string: "https://github.com/BareMetalVI/BareMetalVI/issues")!) }
                } label: {
                    Label("Look at known problems", systemImage: "safari").font(.headline)
                    Text("Opens the page of this project in your browser. You can ask there and attach the file.")
                }
                .padding(.vertical, 4)
            }
        }
        .formStyle(.grouped)
        .sheet(item: Binding(get: { log.map(HelpFile.init) }, set: { log = $0?.text })) { HelpFileView(file: $0) { log = nil } }
    }

    @ViewBuilder
    private func fix(_ trouble: Trouble) -> some View {
        switch trouble {
        case .start: Button("Find the Cause") { model.beginSetup() }.disabled(model.isBusy)
        case .slow:
            let smooth = model.preset == .speed
            Button(smooth ? "Smooth Is On" : "Use Smooth") { model.choose(.speed) }.disabled(smooth || model.isBusy)
        case .sound:
            if model.picks[.sound] == "muted" {
                Button("Turn Sound On") { model.settings.data.picks[.sound] = "on" }.disabled(model.isBusy)
            } else {
                Button("Open Sound Settings") { openURL(URL(string: "x-apple.systempreferences:com.apple.Sound-Settings.extension")!) }
            }
        }
    }
}

struct HelpFile: Identifiable {
    var text: String
    var id: Int { text.count }
}

/// Shows the whole file before it is written.
struct HelpFileView: View {
    var file: HelpFile
    var done: () -> Void
    @State private var problem: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("This is in the file").font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
            Text("Your Mac, your settings, and what the game wrote down while it ran. Names are replaced by marks such as <name>. Look through it, then save it.")
                .foregroundStyle(.secondary)
            let lines = file.text.components(separatedBy: "\n")
            LogView(lines: lines, minHeight: 300, limit: lines.count, opensAtEnd: false)
            if let problem { Label(problem, systemImage: "exclamationmark.triangle.fill") }
            HStack {
                Spacer()
                Button("Cancel", role: .cancel, action: done).keyboardShortcut(.cancelAction)
                Button("Save File…", action: save).keyboardShortcut(.defaultAction).buttonStyle(.borderedProminent)
            }
        }
        .padding(24)
        .frame(width: 680, height: 520)
    }

    private func save() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "BareMetalVI Help.txt"
        panel.allowedContentTypes = [.plainText]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try file.text.write(to: url, atomically: true, encoding: .utf8)
            Panels.reveal(url)
            done()
        } catch { problem = "The file could not be saved there. Choose another folder." }
    }
}
