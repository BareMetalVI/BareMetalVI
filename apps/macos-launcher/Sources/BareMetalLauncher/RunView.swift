import Charts
import SwiftUI

/// What the game does now, or how it went: Settings, History.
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
    @Environment(\.openWindow) private var openWindow
    @State var details = false

    var body: some View {
        let runner = model.runner
        let rows = RunProgress.inShort(runner.summary)
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                if case .finished(let code) = runner.state {
                    let well = runner.endedWell(code) || runner.stoppedByLauncher
                    if runner.logURL != nil, runner.summary.isEmpty {
                        HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Looking at how it went…") }
                    } else {
                        Label(runner.story ?? "", systemImage: well ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                            .font(.title3.weight(.semibold))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if let failure = runner.failure { StartFailureView(failure: failure) }
                    if !well {
                        HStack {
                            Text("Try it again. If it happens again, get help.")
                            Button("Get Help") { model.area = .help; openWindow(id: "main") }
                        }
                    }
                }

                DisclosureGroup("Details", isExpanded: $details) {
                    VStack(alignment: .leading, spacing: 18) {
                        if let log = runner.logURL, let record = runner.record {
                            SettingsSection("How it went, in short", footer: "Times in minutes count from the start. A frame time of 50 ms is 20 real fps.") {
                                if runner.summary.isEmpty {
                                    HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Reading the log…") }
                                } else if rows.isEmpty {
                                    LogView(lines: runner.summary.components(separatedBy: "\n"), height: 260, opensAtEnd: false)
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
                            Text("What the start wrote:")
                            LogView(lines: runner.output, height: 260)
                        }
                    }
                    .padding(.top, 10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }

                if !runner.screenshots.isEmpty {
                    SettingsSection("Screenshots") { ScreenshotStrip(urls: runner.screenshots) }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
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
