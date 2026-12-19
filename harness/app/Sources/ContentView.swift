import SwiftUI
import UniformTypeIdentifiers

/// Experiment 01 harness UI — deliberately minimal: pick a package,
/// pick a step count (the cell), run the fixed 36-run cell, watch the
/// live TAESD preview, share the results folder's CSV when done.
struct ContentView: View {
    @StateObject private var engine = HarnessEngine()
    @State private var importing = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Package (Documents/packages/<ID>)") {
                    if engine.packages.isEmpty {
                        Text("No complete package found. Copy a candidate folder (A1, A2, A3, B1, B2 or C1 — .mlmodelc set + vocab.json + merges.txt) into the app's packages folder via Files, or import it below.")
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
                    Text("Documents/exp01-results/runs.csv + runs.json + per-run PNGs. Share runs.csv from the Files app (On My iPhone → DraftSpike Harness → exp01-results) for scoring.")
                        .font(.footnote)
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
        }
    }
}
