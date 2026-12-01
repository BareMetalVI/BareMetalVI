import AppKit
import SwiftUI

/// Settings → General: game folder, build and runtime, run options, and appearance.
struct GeneralView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var settings = model.settings
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                SettingsSection("Game", padding: 12) {
                    PathRow(
                        title: "Game folder",
                        symbol: "shippingbox",
                        path: settings.data.gameFolder,
                        placeholder: "Choose the folder of your own copy of the game",
                        choose: {
                            if let url = Panels.chooseFolder(message: "Choose the game folder (the one with game_*master.exe). The launcher only reads it.") {
                                settings.data.gameFolder = url.path
                            }
                        },
                        reveal: settings.gameFolder.map { url in { Panels.reveal(url) } }
                    )
                    if model.gameFolderReady == false {
                        Label("No game_*master.exe found in this folder.", systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }

                SettingsSection("Build and runtime", padding: 12) {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 10) {
                        GridRow {
                            Text("Build")
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                                .gridColumnAlignment(.trailing)
                            buildPicker
                        }
                        GridRow {
                            Text("Runtime")
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                            Picker("Runtime", selection: $settings.data.runtime) {
                                ForEach(Runtime.allCases) { runtime in
                                    Text(runtime.title).tag(runtime)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .fixedSize()
                        }
                        GridRow {
                            Text("Console")
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                                .gridCellAnchor(.topTrailing)
                            VStack(alignment: .leading, spacing: 4) {
                                ConsolePicker(selection: $settings.data.console)
                                    .labelsHidden()
                                    .fixedSize()
                                Text(model.automaticConsole.label)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                if model.seriesXUnavailable {
                                    Text(ConsoleModel.seriesXUnavailableReason)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                        GridRow {
                            Text("Switches")
                                .font(.system(size: 13))
                                .foregroundStyle(.secondary)
                            HStack(spacing: 10) {
                                PresetPicker().fixedSize()
                                let count = model.effectiveSwitches.count
                                Text("\(count) \(count == 1 ? "switch" : "switches") set")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .monospacedDigit()
                                Button("Edit…") { model.settingsPage = .switches }
                            }
                        }
                    }
                }

                SettingsSection("Run options", padding: 12) {
                    VStack(alignment: .leading, spacing: 8) {
                        if model.buildHasMute {
                            Toggle("Mute audio", isOn: Binding(
                                get: { settings.data.quick.mute },
                                set: { value in settings.updateQuick { $0.mute = value } }
                            ))
                            .help("Sets BAREMETAL_MUTE=1: the title's sound is mixed and dropped.")
                        }
                        Toggle("Keep the game folder read-only during the run", isOn: $settings.data.protectGameFolder)
                            .help("Runs the script under sandbox-exec with writes to the game folder denied.")
                        HStack(spacing: 8) {
                            Toggle("Screenshot the game window every", isOn: $settings.data.captureWindow)
                            Stepper(value: $settings.data.captureEvery, in: 5...120, step: 5) {
                                Text("\(settings.data.captureEvery) s").monospacedDigit()
                            }
                            .disabled(!settings.data.captureWindow)
                        }
                        .help("Uses screencapture; macOS asks for Screen Recording permission the first time.")
                    }

                    Hairline()

                    HStack {
                        Button("Game window settings…", systemImage: "macwindow") {
                            guard let build = model.selectedBuild else { return }
                            Task { await Shell.run("/bin/bash", ["tools/macos/run-native.sh", "--settings"], in: build.path) }
                        }
                        .help("The runtime's own panel (tools/macos/run-native.sh --settings): HUD size, app name, icon, window mode.")
                        .disabled(model.selectedBuild == nil)
                        Spacer()
                    }
                }

                SettingsSection("Appearance", padding: 12) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Theme")
                            .font(.system(size: 13, weight: .medium))
                        ThemeSwatchPicker(selection: $settings.data.theme)
                    }

                    Hairline()

                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 12) {
                            Text("Background")
                                .font(.system(size: 13, weight: .medium))
                            Picker("Background", selection: $settings.data.backgroundStyle) {
                                ForEach(BackdropStyle.allCases) { style in
                                    Text(style.title).tag(style)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .fixedSize()
                        }

                        switch settings.data.backgroundStyle {
                        case .gameSplash:
                            Text("Uses xbs_splash.png from the game folder, or the theme gradient when unavailable.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        case .gradient:
                            Text("Uses the active theme's vertical gradient.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        case .custom:
                            PathRow(
                                title: "Custom picture",
                                symbol: "photo",
                                path: settings.data.backgroundImage,
                                placeholder: "Choose an image file for the home backdrop",
                                choose: {
                                    let start = settings.data.backgroundImage.map { URL(fileURLWithPath: $0).deletingLastPathComponent() }
                                    if let url = Panels.chooseImage(message: "Choose a custom picture for the home backdrop.", start: start) {
                                        settings.data.backgroundImage = url.path
                                        Task { await model.loadArt() }
                                    }
                                },
                                reveal: settings.data.backgroundImage.map { path in { Panels.reveal(URL(fileURLWithPath: path)) } }
                            )
                            if model.art.customBackgroundFailed {
                                Label("Could not load this image file.", systemImage: "exclamationmark.triangle.fill")
                                    .font(.caption)
                                    .foregroundStyle(.orange)
                            }
                        }
                    }
                }
            }
            .padding(18)
        }
    }

    private var buildPicker: some View {
        @Bindable var settings = model.settings
        let built = model.builds.builtBuilds
        return HStack(spacing: 10) {
            if built.isEmpty {
                Text(model.builds.loading ? "Looking for builds…" : "No build yet.")
                    .foregroundStyle(.secondary)
                Button("Build one…") { model.settingsPage = .builds }
            } else {
                Picker("Build", selection: Binding(
                    get: { model.selectedBuild?.id ?? "" },
                    set: { settings.data.selectedBuild = $0 }
                )) {
                    ForEach(built) { build in
                        Text("\(build.label) (\(build.commit))").tag(build.id)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 380, alignment: .leading)
                .fixedSize(horizontal: true, vertical: false)
                if let build = model.selectedBuild {
                    RuntimeBadges(build: build)
                }
            }
        }
    }

    nonisolated static func hasExecutable(_ folder: URL) -> Bool {
        let items = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        return items.contains { $0.lowercased().hasPrefix("game_") && $0.lowercased().hasSuffix("master.exe") }
    }

    static func elapsed(from start: Date?, to end: Date) -> String {
        guard let start else { return "–" }
        let seconds = max(0, Int(end.timeIntervalSince(start)))
        return String(format: "%d:%02d", seconds / 60, seconds % 60)
    }
}

struct ThemeSwatchPicker: View {
    @Binding var selection: String
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        HStack(spacing: 10) {
            ForEach(Theme.all) { option in
                let selected = Theme.named(selection).id == option.id
                Button {
                    selection = option.id
                } label: {
                    VStack(alignment: .leading, spacing: 8) {
                        ZStack(alignment: .bottomLeading) {
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(LinearGradient(
                                    colors: option.swatchStops,
                                    startPoint: .top,
                                    endPoint: .bottom
                                ))
                                .frame(height: 36)
                            HStack(spacing: 5) {
                                RoundedRectangle(cornerRadius: 2.5, style: .continuous)
                                    .fill(option.playTop)
                                    .frame(width: 24, height: 8)
                                RoundedRectangle(cornerRadius: 2.5, style: .continuous)
                                    .fill(Color.white.opacity(0.24))
                                    .frame(width: 14, height: 8)
                            }
                            .padding(8)
                        }
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(Color.white.opacity(0.10), lineWidth: 1)
                        )

                        HStack(spacing: 6) {
                            VStack(alignment: .leading, spacing: 1) {
                                Text(option.name)
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundStyle(.primary)
                                Text(option.subtitle)
                                    .font(.system(size: 10.5))
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            Spacer(minLength: 4)
                            if selected {
                                Image(systemName: "checkmark.circle.fill")
                                    .font(.system(size: 13))
                                    .foregroundStyle(colorScheme == .dark ? option.accentSoft : option.accent)
                            }
                        }
                    }
                    .padding(9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 9, style: .continuous)
                            .fill(selected
                                ? option.accent.opacity(colorScheme == .dark ? 0.14 : 0.08)
                                : (colorScheme == .dark ? Color.white.opacity(0.03) : Color.black.opacity(0.02)))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 9, style: .continuous)
                            .strokeBorder(
                                selected
                                    ? (colorScheme == .dark ? option.accentSoft.opacity(0.65) : option.accent.opacity(0.65))
                                    : (colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.08)),
                                lineWidth: selected ? 1.5 : 1
                            )
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
    }
}

struct PresetPicker: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Picker("Preset", selection: Binding(
            get: { model.activePreset?.id ?? "custom" },
            set: { id in
                if let preset = model.availablePresets.first(where: { $0.id == id }) { model.settings.apply(preset) }
            }
        )) {
            ForEach(model.availablePresets) { Text($0.name).tag($0.id) }
            if model.activePreset == nil { Text("Custom").tag("custom") }
        }
        .labelsHidden()
    }
}

struct Metric: View {
    var title: String
    var value: String

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 22, weight: .semibold).monospacedDigit())
                .lineLimit(1)
        }
    }
}

struct RuntimeBadges: View {
    @Environment(\.theme) private var theme
    @Environment(\.colorScheme) private var colorScheme
    var build: BuildInfo

    var body: some View {
        HStack(spacing: 5) {
            ForEach(Runtime.allCases) { runtime in
                let ready = build.supports(runtime)
                Text(runtime.shortTitle)
                    .font(.system(size: 10.5, weight: .medium))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2.5)
                    .foregroundStyle(ready ? (colorScheme == .dark ? theme.accentSoft : theme.accent) : .secondary)
                    .background(
                        ready
                            ? theme.accent.opacity(colorScheme == .dark ? 0.16 : 0.11)
                            : Color.primary.opacity(0.05),
                        in: RoundedRectangle(cornerRadius: 5, style: .continuous)
                    )
                    .help(ready ? "Built for \(runtime.title)" : "Not built for \(runtime.title)")
            }
        }
    }
}

struct ScreenshotStrip: View {
    @Environment(\.colorScheme) private var colorScheme
    var urls: [URL]

    var body: some View {
        ScrollView(.horizontal) {
            HStack(spacing: 10) {
                ForEach(urls, id: \.self) { url in
                    VStack(alignment: .leading, spacing: 4) {
                        if let image = NSImage(contentsOf: url) {
                            Image(nsImage: image)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(height: 108)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                                        .strokeBorder(colorScheme == .dark ? Color.white.opacity(0.10) : Color.black.opacity(0.10), lineWidth: 1)
                                )
                        } else {
                            Image(systemName: "photo")
                                .foregroundStyle(.secondary)
                                .frame(width: 156, height: 108)
                                .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        }
                        Text(url.lastPathComponent)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .frame(maxWidth: 176, alignment: .leading)
                    }
                    .onTapGesture(count: 2) { NSWorkspace.shared.open(url) }
                    .help("Double-click to open")
                }
            }
        }
    }
}

struct ConsolePicker: View {
    @Environment(AppModel.self) private var model
    @Binding var selection: ConsoleModel

    var body: some View {
        Picker("Console", selection: $selection) {
            ForEach(ConsoleModel.allCases) { console in
                Text(console.title).tag(console)
                    .selectionDisabled(console == .seriesX && model.seriesXUnavailable)
            }
        }
    }
}
