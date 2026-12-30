import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// DraftSpike Build 8 UI (Build 6 ANE staged warm-up narration +
/// per-file result shares; the zip export is gone, and so is
/// Build 7's GPU bridge — see HarnessEngine's header).
///
/// PRIMARY: the zero-wait demo — André's frontier experience
/// (Grok Imagine / Draw Things). A prompt field + Generate; on tap
/// the canvas instantly shows a seeded-noise shimmer frame, then
/// each diffusion step's TAESD preview crossfades in progressively
/// sharper (noise → defined → final VAE image), with step + elapsed
/// ticking live. Never a blank canvas, never a spinner-only wait.
///
/// The pipeline pre-warms in the background at launch (Warm-up
/// section: stage + elapsed + Retry if a load was killed), and the
/// Exp01 36-run measurement cell remains as a secondary section.
struct ContentView: View {
    @StateObject private var engine = HarnessEngine()
    @State private var importing = false
    @State private var sharePayload: SharePayload?

    var body: some View {
        NavigationStack {
            Form {
                Section("Live demo — zero wait") {
                    TextField("Describe the image…", text: $engine.demoPrompt, axis: .vertical)
                        .lineLimit(1...3)
                        .disabled(engine.isDemoRunning)
                    Picker("Steps", selection: $engine.demoSteps) {
                        ForEach(engine.selectedSpec?.stepOptions ?? [4], id: \.self) { n in
                            Text("\(n) steps").tag(n)
                        }
                    }
                    .pickerStyle(.segmented)
                    Button("Generate") { engine.runDemo() }
                        .font(.headline)
                        .disabled(engine.isBusy || engine.selectedPackage == nil)
                    demoCanvas
                    if !engine.demoCaption.isEmpty || engine.isDemoRunning {
                        HStack {
                            Text(engine.demoCaption)
                            Spacer()
                            if engine.isDemoRunning {
                                Text(engine.demoElapsedText).monospaced()
                            }
                        }
                        .font(.footnote)
                    }
                }

                Section("Warm-up (pipeline pre-loads at launch)") {
                    LabeledContent("Stage", value: engine.warmStage)
                    if engine.isLoadingPipeline {
                        LabeledContent("Elapsed", value: engine.warmElapsedText)
                        ProgressView()
                    }
                    if let failure = engine.warmFailure {
                        Text(failure).font(.footnote).foregroundStyle(.red)
                        Button("Retry load") { engine.retryPrewarm() }
                    }
                    Text("The model loads once, in the background, when the app opens — with the system progress popup (BGContinued) if you leave the app. Generate never waits for a load: if warm-up is still running, the shimmer frame appears instantly and generation starts the moment the model is warm.")
                        .font(.footnote)
                }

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
                            engine.packageSelectionChanged()
                        }
                        if let pkg = engine.selectedPackage {
                            LabeledContent("Source", value: pkg.isBundled ? "bundled in app" : "imported")
                            LabeledContent("On disk", value: "\(pkg.totalBytes) bytes")
                            LabeledContent("TAESD preview", value: pkg.hasTAESD ? "included" : "MISSING — previews will not decode")
                            LabeledContent("Baked size", value: "\(pkg.spec.imageSize)×\(pkg.spec.imageSize)")
                        }
                    }
                    Button("Import package folder…") { importing = true }
                        .disabled(engine.isBusy)
                }

                Section("Exp01 cell (candidate × steps = 36 runs)") {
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
                            .disabled(engine.isBusy || engine.selectedPackage == nil)
                    }
                    if !engine.progressText.isEmpty {
                        Text(engine.progressText).font(.footnote).monospaced()
                    }
                    if !engine.statusLine.isEmpty {
                        Text(engine.statusLine).font(.footnote)
                    }
                    LabeledContent("Runs recorded", value: "\(engine.completedRuns)")
                }

                Section("Cell live preview (TAESD, per step)") {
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
                    Text("The two text artifacts, shared one at a time — each is a few KB and drops straight into chat. (The old whole-folder zip export was removed in Build 7: the PNGs bloated it past the upload limit.) A crash during load still leaves the log, and the log is the evidence — it shares on its own.")
                        .font(.footnote)
                    Button("Share runs.csv") { runFileExport(.runsCSV) }
                        .disabled(engine.isBusy)
                    Button("Share cell-log.txt") { runFileExport(.cellLog) }
                        .disabled(engine.isBusy)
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

    /// The demo canvas: current frame (noise → previews → final)
    /// with the progressive blur, a crossfade on every new frame,
    /// and an animated shimmer sweep while forming. Before the
    /// first Generate it shows a hint — after a tap it is NEVER
    /// blank.
    private var demoCanvas: some View {
        ZStack {
            if let img = engine.demoCanvas {
                Image(uiImage: img)
                    .resizable().scaledToFit()
                    .blur(radius: engine.demoBlur)
                    .id(engine.demoFrameID)
                    .transition(.opacity)
                if engine.demoShimmer {
                    ShimmerSweep()
                }
            } else {
                RoundedRectangle(cornerRadius: 8)
                    .fill(.quaternary)
                    .aspectRatio(1, contentMode: .fit)
                    .overlay {
                        Text("Tap Generate — the image starts forming instantly, from noise.")
                            .font(.footnote)
                            .multilineTextAlignment(.center)
                            .padding()
                    }
            }
        }
        .animation(.easeInOut(duration: 0.3), value: engine.demoFrameID)
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    /// Per-file export reads the results folder from disk, so it
    /// works from a cold launch before any new run. Every outcome
    /// lands in exportMessage — sharing (with the file's size) or
    /// the exact reason there is nothing to share — never silence.
    private func runFileExport(_ file: ResultsFile) {
        switch engine.exportResultsFile(file) {
        case .ready(let url, let bytes):
            engine.exportMessage = "Sharing \(url.lastPathComponent) (\(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)))…"
            sharePayload = SharePayload(url: url)
        case .unavailable(let message):
            engine.exportMessage = message
        }
    }
}

/// Animated light sweep over the forming image — the "shim" that
/// makes the first frame read as alive while it is still noise.
private struct ShimmerSweep: View {
    @State private var phase: CGFloat = -1
    var body: some View {
        GeometryReader { geo in
            LinearGradient(
                colors: [.clear, .white.opacity(0.28), .clear],
                startPoint: .leading, endPoint: .trailing)
                .frame(width: geo.size.width * 0.6)
                .offset(x: phase * geo.size.width * 1.6)
                .onAppear {
                    withAnimation(.linear(duration: 1.4).repeatForever(autoreverses: false)) {
                        phase = 1
                    }
                }
        }
        .allowsHitTesting(false)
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
