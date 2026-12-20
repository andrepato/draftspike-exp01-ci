import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Experiment 01 harness UI — deliberately minimal: pick a package,
/// pick a step count (the cell), run the fixed 36-run cell, watch the
/// live TAESD preview, then export the whole results folder as one
/// zip from the share sheet.
struct ContentView: View {
    @StateObject private var engine = HarnessEngine()
    @State private var importing = false
    @State private var sharePayload: SharePayload?

    var body: some View {
        NavigationStack {
            Form {
                Section("Package") {
                    if engine.packages.isEmpty {
                        Text("No complete package found. Bundled candidates load from inside the app; alternatively import a candidate folder (A1, A2, A3, B1, B2 or C1) below.")
                            .font(.footnote)
                    } else {
                        Picker("Candidate", selection: $engine.selectedPackageID) {
                            ForEach(engine.packages) { pkg in
                                Text("\(pkg.id) — \(pkg.spec.modelLabel)").tag(pkg.id)
                            }
                        }
                        .onChange(of: engine.selectedPackageID) { _, _ in
                            if let spec = engine.selectedSpec {
                                engine.selectedSteps = spec.stepOptions.last ?? 4
                            }
                        }
                        if let pkg = engine.selectedPackage {
                            LabeledContent("Source", value: pkg.isBundled ? "bundled in app" : "imported")
                            LabeledContent("On disk", value: "\(pkg.totalBytes) bytes")
                            LabeledContent("TAESD preview", value: pkg.hasTAESD ? "included" : "MISSING — previews will not decode")
                            LabeledContent("Baked size", value: "\(pkg.spec.imageSize)×\(pkg.spec.imageSize)")
                        }
                    }
                    Button("Import package folder…") { importing = true }
                        .disabled(engine.isRunning)
                }

                Section("Cell (candidate × steps = 36 runs)") {
                    if let spec = engine.selectedSpec {
                        Picker("Steps", selection: $engine.selectedSteps) {
                            ForEach(spec.stepOptions, id: \.self) { n in
                                Text("\(n) steps").tag(n)
                            }
                        }
                        .pickerStyle(.segmented)
                    }
                    if engine.isRunning {
                        Button("Cancel cell", role: .destructive) { engine.cancelCell() }
                    } else {
                        Button("Run cell") { engine.runCell() }
                            .disabled(engine.selectedPackage == nil)
                    }
                    if !engine.progressText.isEmpty {
                        Text(engine.progressText).font(.footnote).monospaced()
                    }
                    if !engine.statusLine.isEmpty {
                        Text(engine.statusLine).font(.footnote)
                    }
                    LabeledContent("Runs recorded", value: "\(engine.completedRuns)")
                }

                Section("Live preview (TAESD, per step)") {
                    if let img = engine.lastPreview {
                        Image(uiImage: img)
                            .resizable().scaledToFit()
                    } else {
                        Text("No preview yet.").font(.footnote)
                    }
                }

                Section("Last final image (VAE decode)") {
                    if let img = engine.lastFinal {
                        Image(uiImage: img)
                            .resizable().scaledToFit()
                    } else {
                        Text("No final image yet.").font(.footnote)
                    }
                }

                Section("Results") {
                    Text("Everything under Documents/exp01-results/ — runs.csv, runs.json and every run's PNGs — in one zip, ready to AirDrop or drop into chat for scoring.")
                        .font(.footnote)
                    Button("Export results (.zip)") { runExport() }
                        .disabled(engine.isRunning)
                    if !engine.exportMessage.isEmpty {
                        Text(engine.exportMessage).font(.footnote)
                    }
                    Button("Refresh packages") { engine.refreshPackages() }
                }
            }
            .navigationTitle("DraftSpike Exp01")
            .fileImporter(isPresented: $importing,
                          allowedContentTypes: [.folder],
                          allowsMultipleSelection: false) { result in
                if case .success(let urls) = result, let url = urls.first {
                    engine.importPackage(from: url)
                }
            }
            .sheet(item: $sharePayload) { payload in
                ShareSheet(items: [payload.url])
            }
        }
    }

    /// Export reads the results folder from disk, so it works from a
    /// cold launch before any new run. Every outcome lands in
    /// exportMessage — created (with the archive's size), no results
    /// yet, or the failure — never silence.
    private func runExport() {
        switch engine.exportResultsZip() {
        case .ready(let url, let bytes):
            engine.exportMessage = "Created \(url.lastPathComponent) (\(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)))."
            sharePayload = SharePayload(url: url)
        case .noResults:
            engine.exportMessage = "No results yet — run a cell first, then export. Nothing was zipped."
        case .failed(let message):
            engine.exportMessage = "Export failed: \(message)"
        }
    }
}

private struct SharePayload: Identifiable {
    let id = UUID()
    let url: URL
}

private struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
