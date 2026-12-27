import Foundation
import CoreML
import StableDiffusion
import UIKit

/// Experiment 01 harness engine — Build 5.
///
/// Build 5 changes (André's order 2026-12-27, after the Build 4
/// A1 crash was proven from the retrieved crash log):
///  - TAESD preview conversion honours the model's declared
///    Float16 output (see TAESDPreview.swift / TAESDConversion).
///  - The pre-warm is now GENUINELY resident: Build 4 loaded with
///    reduceMemory: true, whose loadResources() only prewarms
///    (load → unload per model), so every tap reloaded
///    TE → UNet → VAE. Build 5 loads with reduceMemory: false —
///    the models stay loaded in PipelineBox — and every load
///    appends a "load" RunRecord carrying the load wall time and
///    the peak phys_footprint sampled DURING the load, so the
///    resident footprint on the 4 GB iPhone 13 is measured, not
///    assumed.
///  - The app ships with the Increased Memory Limit entitlement
///    (App ID capability + regenerated profile), so the resident
///    load runs against the raised per-process ceiling.
///
/// Experiment 01 harness engine — Build 4.
///
/// Build 3's fatal shape: the pipeline was loaded ON TAP inside
/// runCell() — 30 s+ of blank "Loading pipeline…" (ANE compile),
/// and a crash in that window left no evidence (the killed-run
/// marker is only written after load, and the exporter refused a
/// log-only zip). André ran it, it crashed, and he rejected the
/// experience: he expects generation from second 0.
///
/// Build 4 architecture:
///  1. PRE-WARM AT LAUNCH — the selected package's pipeline loads in
///     the background as soon as the app launches, with stage +
///     elapsed in-app and a BGContinuedProcessingTask registered
///     for the load. The loaded pipeline stays resident in
///     PipelineBox and is reused by the demo and the cell — no
///     reload per run, nothing loads on tap.
///  2. LOAD-CRASH DIAGNOSTICS — a load-in-progress marker is written
///     (flushed) BEFORE loadResources(), footprint logged before and
///     after, cleared on success. A leftover marker at launch is
///     recovered by RunRecorder as a "killed-load" record, and the
///     pre-warm is then NOT auto-retried (manual Retry only), so a
///     load jetsam cannot crash-loop.
///     Deviation, recorded honestly: the vendored pipeline's
///     loadResources() is a single monolithic call (with
///     reduceMemory it prewarms text-encoder → UNet → VAE
///     internally, one at a time), so per-component sub-step
///     logging would require forking the vendored pipeline. The
///     marker brackets the whole call instead: stage text shows
///     "Loading pipeline (ANE compile)…" with live elapsed, and a
///     kill anywhere inside loadResources() is still caught.
///  3. ZERO-WAIT DEMO (primary) — type a prompt, tap Generate: the
///     canvas shows a seeded-noise shimmer frame in the same frame
///     (<100 ms, generated locally from the run's seed), then each
///     diffusion step's TAESD preview crossfades in progressively
///     sharper (ProgressiveSharpness) until the final VAE image.
///     If the pipeline is still warming, the shimmer still appears
///     instantly and generation starts the moment it is warm.
///  4. The 36-run Exp01 cell stays as a secondary section, reusing
///     the warm pipeline; RunRecorder records/markers unchanged.
@MainActor
final class HarnessEngine: ObservableObject {

    struct DiscoveredPackage: Identifiable, Equatable {
        var id: String { spec.id }
        let spec: CandidateSpec
        let url: URL
        let totalBytes: Int64
        let hasTAESD: Bool
        let isBundled: Bool
    }

    /// Holds the warm pipeline across tasks. The vendored
    /// StableDiffusionPipeline is a struct wrapping reference-type
    /// models; the box is the single owner, guarded by a lock, and
    /// load/generate never run concurrently (the engine's busy
    /// flags guarantee that on the main actor).
    final class PipelineBox: @unchecked Sendable {
        private let lock = NSLock()
        private var pipeline: StableDiffusionPipeline?
        private var taesd: TAESDPreviewDecoder?
        private(set) var packageID: String?
        private(set) var loadInProgress = false
        private(set) var loadError: String?

        func beginLoad(packageID: String) {
            lock.lock()
            loadInProgress = true
            loadError = nil
            self.packageID = packageID
            lock.unlock()
        }
        func store(pipeline: StableDiffusionPipeline, taesd: TAESDPreviewDecoder?) {
            lock.lock()
            self.pipeline = pipeline
            self.taesd = taesd
            loadInProgress = false
            lock.unlock()
        }
        func failLoad(_ message: String) {
            lock.lock()
            loadInProgress = false
            loadError = message
            pipeline = nil
            taesd = nil
            lock.unlock()
        }
        func snapshot() -> (pipeline: StableDiffusionPipeline, taesd: TAESDPreviewDecoder?, packageID: String)? {
            lock.lock(); defer { lock.unlock() }
            guard let pipeline, let packageID else { return nil }
            return (pipeline, taesd, packageID)
        }
        func state() -> (warmPackageID: String?, loading: Bool, error: String?) {
            lock.lock(); defer { lock.unlock() }
            return (pipeline != nil ? packageID : nil, loadInProgress, loadError)
        }
        func clear() -> StableDiffusionPipeline? {
            lock.lock(); defer { lock.unlock() }
            let old = pipeline
            pipeline = nil; taesd = nil; packageID = nil; loadError = nil
            return old
        }
    }

    @Published var packages: [DiscoveredPackage] = []
    @Published var selectedPackageID: String = "A1"
    @Published var selectedSteps: Int = 4
    @Published var isRunning = false
    @Published var statusLine: String = ""
    @Published var progressText: String = ""
    @Published var lastPreview: UIImage? = nil
    @Published var lastFinal: UIImage? = nil
    @Published var completedRuns: Int = 0
    @Published var exportMessage: String = ""

    // Warm-up state (pre-warm at launch)
    @Published var warmStage: String = "Not loaded yet"
    @Published var warmElapsedText: String = ""
    @Published var isWarm: Bool = false
    @Published var isLoadingPipeline: Bool = false
    @Published var warmFailure: String? = nil

    // Zero-wait demo state
    @Published var demoPrompt: String = "a red fox sitting in snow, morning light, photograph"
    @Published var demoSteps: Int = 4
    @Published var isDemoRunning: Bool = false
    @Published var demoCanvas: UIImage? = nil
    @Published var demoFrameID: Int = 0
    @Published var demoBlur: Double = ProgressiveSharpness.maxBlur
    @Published var demoShimmer: Bool = false
    @Published var demoCaption: String = ""
    @Published var demoElapsedText: String = ""

    var isBusy: Bool { isRunning || isDemoRunning }

    let recorder: RunRecorder
    let box = PipelineBox()
    private var packagesRoot: URL
    private var cancelRequested = false
    /// Candidate whose load was recovered as killed at launch —
    /// auto pre-warm is blocked for it (manual Retry only).
    private var recoveredLoadCandidateID: String? = nil
    private var warmStartedAt: Date? = nil
    private var warmTimer: Timer? = nil
    private var demoStartedAt: Date? = nil
    private var demoTimer: Timer? = nil

    var selectedSpec: CandidateSpec? { CandidateSpec.named(selectedPackageID) }
    var selectedPackage: DiscoveredPackage? { packages.first { $0.id == selectedPackageID } }

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        packagesRoot = docs.appendingPathComponent("packages")
        recorder = RunRecorder(documentsURL: docs)
        try? FileManager.default.createDirectory(at: packagesRoot, withIntermediateDirectories: true)
        // No first-launch copy: bundled packages are discovered and
        // loaded in place from the app bundle (PackageDiscovery).
        completedRuns = recorder.loadRecords().count
        if let recovered = recorder.recoveredLoadMarker {
            recoveredLoadCandidateID = recovered.candidateID
            warmFailure = recovered.killedLoadRecord().failure
            warmStage = "Previous load was killed — not auto-retrying"
        }
        refreshPackages()
        // Pre-warm at launch (unless this package's load was just
        // recovered as killed — no crash loop).
        if let pkg = selectedPackage,
           recoveredLoadCandidateID != pkg.id {
            startPrewarm()
        } else if selectedPackage == nil {
            warmStage = "No package to load"
        }
    }

    // MARK: - Package discovery / import

    func refreshPackages() {
        let bundledRoot = Bundle.main.resourceURL?
            .appendingPathComponent("BundledPackages")
        packages = PackageDiscovery.discover(documentsRoot: packagesRoot,
                                             bundledRoot: bundledRoot)
            .map { DiscoveredPackage(spec: $0.spec, url: $0.url,
                                     totalBytes: $0.totalBytes,
                                     hasTAESD: $0.hasTAESD,
                                     isBundled: $0.isBundled) }
        if let first = packages.first, selectedPackage == nil {
            selectedPackageID = first.id
            selectedSteps = first.spec.stepOptions.last ?? 4
            demoSteps = selectedSteps
        }
    }

    /// Picker changed: if a different package is warm, drop it and
    /// pre-warm the new selection (unless busy or crash-blocked).
    func packageSelectionChanged() {
        if let spec = selectedSpec {
            selectedSteps = spec.stepOptions.last ?? 4
            demoSteps = selectedSteps
        }
        guard !isBusy else { return }
        let state = box.state()
        if state.warmPackageID == selectedPackageID { return }
        if let old = box.clear() {
            Task.detached { old.unloadResources() }
            isWarm = false
        }
        if let pkg = selectedPackage, recoveredLoadCandidateID != pkg.id {
            warmFailure = nil
            startPrewarm()
        }
    }

    /// Import a package folder picked in Files (security-scoped).
    func importPackage(from picked: URL) {
        let name = picked.lastPathComponent
        guard CandidateSpec.named(name) != nil else {
            statusLine = "Folder must be named by candidate ID (A1, A2, A3, B1, B2, C1) — got '\(name)'."
            return
        }
        let scoped = picked.startAccessingSecurityScopedResource()
        defer { if scoped { picked.stopAccessingSecurityScopedResource() } }
        let dest = packagesRoot.appendingPathComponent(name)
        do {
            if FileManager.default.fileExists(atPath: dest.path) {
                try FileManager.default.removeItem(at: dest)
            }
            try FileManager.default.copyItem(at: picked, to: dest)
            statusLine = "Imported package \(name)."
            refreshPackages()
            selectedPackageID = name
            packageSelectionChanged()
        } catch {
            statusLine = "Import failed: \(error.localizedDescription)"
        }
    }

    // MARK: - Results export

    enum ExportOutcome {
        case ready(url: URL, bytes: Int64)
        case noResults
        case failed(String)
    }

    /// One-tap results export. Reads only what RunRecorder finds on
    /// disk, so it works from a cold launch before any new run in
    /// this session. Since Build 4 a log-only folder (crash during
    /// load) also exports — that log IS the evidence.
    func exportResultsZip() -> ExportOutcome {
        do {
            let r = try recorder.exportResultsZip()
            return .ready(url: r.url, bytes: r.bytes)
        } catch ResultsExportError.noResults {
            return .noResults
        } catch let e as ResultsExportError {
            switch e {
            case .unreadableFile(let name):
                return .failed("could not read \(name)")
            case .writeFailed(let why):
                return .failed(why)
            case .noResults:
                return .noResults
            }
        } catch {
            return .failed(error.localizedDescription)
        }
    }

    // MARK: - Samplers

    nonisolated static func physFootprintBytes() -> Int64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Int64(info.phys_footprint) : -1
    }

    /// Build 5: samples phys_footprint while loadResources() runs
    /// (the reviews flagged that Build 4 had NO load-time peak
    /// sampling, so a killed load could never prove memory was the
    /// cause). The peak lands in the load RunRecord's
    /// peakFootprintBytes — the resident-footprint evidence for
    /// the 4 GB iPhone 13.
    private final class LoadFootprintSampler {
        private var peak: Int64 = 0
        private var running = false
        private let lock = NSLock()
        func start() {
            lock.lock(); running = true; lock.unlock()
            DispatchQueue.global(qos: .utility).async { [weak self] in
                while true {
                    guard let self else { return }
                    self.lock.lock()
                    let go = self.running
                    self.lock.unlock()
                    if !go { return }
                    let fp = HarnessEngine.physFootprintBytes()
                    self.lock.lock()
                    if fp > self.peak { self.peak = fp }
                    self.lock.unlock()
                    Thread.sleep(forTimeInterval: 0.05)
                }
            }
        }
        func stop() -> Int64 {
            lock.lock(); running = false
            let p = peak
            lock.unlock()
            return p
        }
    }

    private final class RunSamplers {
        var peakFootprint: Int64 = 0
        var thermalSamples: [String] = []
        private var running = false
        private let lock = NSLock()
        func start() {
            lock.lock(); running = true; lock.unlock()
            DispatchQueue.global(qos: .utility).async { [weak self] in
                while true {
                    guard let self else { return }
                    self.lock.lock()
                    let go = self.running
                    self.lock.unlock()
                    if !go { return }
                    let fp = HarnessEngine.physFootprintBytes()
                    let thermal: String
                    switch ProcessInfo.processInfo.thermalState {
                    case .nominal: thermal = "nominal"
                    case .fair: thermal = "fair"
                    case .serious: thermal = "serious"
                    case .critical: thermal = "critical"
                    @unknown default: thermal = "unknown"
                    }
                    self.lock.lock()
                    if fp > self.peakFootprint { self.peakFootprint = fp }
                    self.thermalSamples.append(thermal)
                    self.lock.unlock()
                    Thread.sleep(forTimeInterval: 0.25)
                }
            }
        }
        func stop() -> (peak: Int64, thermal: [String]) {
            lock.lock(); running = false
            let p = peakFootprint, t = thermalSamples
            lock.unlock()
            return (p, t)
        }
    }

    private final class StepCollector {
        var callbackTimes: [(step: Int, at: Date)] = []
        var taesdTimesMs: [Double] = []
        var previewsDecoded = 0
        var firstPreviewAt: Date? = nil
        let lock = NSLock()
        func reset() {
            lock.lock()
            callbackTimes = []; taesdTimesMs = []; previewsDecoded = 0; firstPreviewAt = nil
            lock.unlock()
        }
    }

    // MARK: - Pre-warm (load once, keep resident)

    /// Manual Retry — the ONLY way to re-attempt a load whose
    /// previous attempt was recovered as killed at launch.
    func retryPrewarm() {
        recoveredLoadCandidateID = nil
        warmFailure = nil
        startPrewarm()
    }

    func startPrewarm() {
        guard let pkg = selectedPackage else { return }
        let state = box.state()
        if state.loading || state.warmPackageID == pkg.id { return }
        isLoadingPipeline = true
        isWarm = false
        warmFailure = nil
        warmStage = "Loading \(pkg.id) pipeline (ANE compile)…"
        warmStartedAt = Date()
        warmElapsedText = "0.0s"
        startWarmTimer()
        recorder.logCell("prewarm start: \(pkg.id) \(pkg.spec.modelLabel)")
        let box = self.box
        let recorder = self.recorder
        Task.detached(priority: .userInitiated) { [weak self] in
            let ok = await Self.performLoad(pkg: pkg, box: box, recorder: recorder)
            guard let self else { return }
            await MainActor.run {
                self.isLoadingPipeline = false
                self.stopWarmTimer()
                if ok {
                    self.isWarm = true
                    self.warmStage = "\(pkg.id) warm — ready, generation starts instantly"
                    if let started = self.warmStartedAt {
                        self.warmElapsedText = String(format: "loaded in %.1fs", Date().timeIntervalSince(started))
                    }
                } else {
                    self.warmFailure = box.state().error ?? "pipeline load failed"
                    self.warmStage = "Load failed"
                }
            }
        }
    }

    /// The load itself, run off the main actor. Writes the
    /// load-in-progress marker (flushed) BEFORE loadResources(),
    /// logs footprint before/after, clears the marker on any
    /// completed outcome (success or thrown error — a process kill
    /// is the only path that leaves it behind, which is the point).
    nonisolated static func performLoad(pkg: DiscoveredPackage,
                                        box: PipelineBox,
                                        recorder: RunRecorder) async -> Bool {
        if box.state().warmPackageID == pkg.id { return true }
        box.beginLoad(packageID: pkg.id)
        let footprintBefore = physFootprintBytes()
        recorder.markLoadStarted(LoadMarker(
            candidateID: pkg.id,
            startedAt: ISO8601DateFormatter().string(from: Date()),
            footprintBeforeBytes: footprintBefore))
        ContinuedProcessing.load.submit(
            title: "Warming up DraftSpike",
            subtitle: "Loading \(pkg.id) model…",
            totalUnits: 100,
            log: { recorder.logCell($0) })
        ContinuedProcessing.load.stateProvider = {
            let s = box.state()
            return (active: s.loading, finished: s.warmPackageID == pkg.id)
        }
        let loadStart = Date()
        // Build 5: sample phys_footprint THROUGH the load so the
        // load record carries a real peak, not just before/after.
        let sampler = LoadFootprintSampler()
        sampler.start()
        do {
            let mlConfig = MLModelConfiguration()
            mlConfig.computeUnits = .cpuAndNeuralEngine
            // Build 5: reduceMemory FALSE — the fix for Build 4's
            // false "resident" claim. With reduceMemory: true the
            // vendored loadResources() only prewarms (each model
            // loads then unloads), so every tap reloaded
            // TE → UNet → VAE. With false, loadResources() loads
            // every model and they STAY loaded in the box.
            let pipeline = try StableDiffusionPipeline(
                resourcesAt: pkg.url, controlNet: [],
                configuration: mlConfig, disableSafety: true,
                reduceMemory: false)
            try pipeline.loadResources()
            let loadMs = Date().timeIntervalSince(loadStart) * 1000
            let footprintAfter = physFootprintBytes()
            let peakDuringLoad = sampler.stop()
            let taesd = pkg.hasTAESD
                ? TAESDPreviewDecoder(packageURL: pkg.url, modelName: pkg.spec.taesdModelName)
                : nil
            box.store(pipeline: pipeline, taesd: taesd)
            recorder.clearLoadMarker()
            recorder.logCell(String(format: "pipeline load OK: %.0f ms, footprint before %d, peak during load %d, after %d bytes (RESIDENT, reduceMemory off)", loadMs, footprintBefore, peakDuringLoad, footprintAfter))
            // Build 5: the load itself gets a run record, so
            // runs.csv carries the resident footprint evidence
            // (peak_footprint_bytes = sampled peak during load,
            // total_ms = load wall time).
            recorder.appendRecord(RunRecord(
                candidateID: pkg.id, cellLabel: "LOAD-\(pkg.id)",
                promptIndex: -1, prompt: "", seed: 0, steps: 0,
                runKind: "load", ttfpMs: -1, stepTimesMs: [],
                taesdDecodeTimesMs: [], previewsDecoded: 0,
                finalDecodeMs: 0, totalMs: loadMs,
                peakFootprintBytes: peakDuringLoad,
                thermalSummary: "", producedImage: false,
                failure: "resident load (reduceMemory off): footprint "
                    + "before \(footprintBefore) B, after \(footprintAfter) B"))
            ContinuedProcessing.load.update(completedUnits: 100, totalUnits: 100,
                                            subtitle: "\(pkg.id) ready")
            ContinuedProcessing.load.finish(success: true)
            return true
        } catch {
            let loadMs = Date().timeIntervalSince(loadStart) * 1000
            let peakDuringLoad = sampler.stop()
            recorder.clearLoadMarker()
            recorder.logCell("pipeline load FAILED: \(error.localizedDescription)")
            recorder.appendRecord(RunRecord(
                candidateID: pkg.id, cellLabel: "LOAD-\(pkg.id)",
                promptIndex: -1, prompt: "", seed: 0, steps: 0,
                runKind: "load-failed", ttfpMs: -1, stepTimesMs: [],
                taesdDecodeTimesMs: [], previewsDecoded: 0,
                finalDecodeMs: 0, totalMs: loadMs,
                peakFootprintBytes: peakDuringLoad,
                thermalSummary: "", producedImage: false,
                failure: "pipeline load failed: \(error.localizedDescription)"))
            box.failLoad(error.localizedDescription)
            ContinuedProcessing.load.finish(success: false)
            return false
        }
    }

    /// Wait for / trigger a warm pipeline for `pkg` from a worker
    /// task. If another load is in flight, poll it; if none, load
    /// here. Returns false on load failure.
    nonisolated static func ensureWarm(pkg: DiscoveredPackage,
                                       box: PipelineBox,
                                       recorder: RunRecorder) async -> Bool {
        if box.state().warmPackageID == pkg.id { return true }
        if box.state().loading {
            while box.state().loading {
                try? await Task.sleep(nanoseconds: 100_000_000)
                if box.state().warmPackageID == pkg.id { return true }
            }
            return box.state().warmPackageID == pkg.id
        }
        return await performLoad(pkg: pkg, box: box, recorder: recorder)
    }

    private func startWarmTimer() {
        warmTimer?.invalidate()
        warmTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let started = self.warmStartedAt, self.isLoadingPipeline else { return }
                self.warmElapsedText = String(format: "%.1fs", Date().timeIntervalSince(started))
            }
        }
    }
    private func stopWarmTimer() { warmTimer?.invalidate(); warmTimer = nil }

    // MARK: - Zero-wait demo

    /// Generate ONE image from the user's own prompt, the frontier
    /// way: the seeded-noise shimmer frame is set synchronously on
    /// the main actor in this very call (same frame as the tap),
    /// before any model work is awaited. Per-step TAESD previews
    /// then replace it, progressively sharper, ending with the
    /// final VAE image at blur 0.
    func runDemo() {
        guard !isBusy, let pkg = selectedPackage, let spec = selectedSpec else { return }
        let prompt = demoPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else {
            demoCaption = "Type a prompt first."
            return
        }
        let steps = demoSteps
        let seed = UInt32.random(in: 1...999_999)

        // — Instant visual, same frame as the tap —
        isDemoRunning = true
        demoStartedAt = Date()
        demoElapsedText = "0.0s"
        demoCanvas = Self.noiseUIImage(seed: seed, size: 192)
        demoBlur = ProgressiveSharpness.blurRadius(step: 0, totalSteps: steps)
        demoFrameID += 1
        demoShimmer = true
        demoCaption = isWarm
            ? "Forming… step 0/\(steps)"
            : "Forming… warming up first: \(warmStage)"
        startDemoTimer()
        recorder.logCell("demo start: prompt \"\(prompt)\" seed \(seed) steps \(steps) candidate \(spec.id) warm=\(isWarm)")

        let box = self.box
        let recorder = self.recorder
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            let warm = await Self.ensureWarm(pkg: pkg, box: box, recorder: recorder)
            guard warm, let snap = box.snapshot(), snap.packageID == pkg.id else {
                recorder.logCell("demo aborted: pipeline not warm (\(box.state().error ?? "unknown"))")
                ContinuedProcessing.generation.finish(success: false)
                await MainActor.run {
                    self.isDemoRunning = false
                    self.demoShimmer = false
                    self.demoCaption = "Model load failed — see Warm-up above, then Retry."
                    self.stopDemoTimer()
                    self.isWarm = box.state().warmPackageID == pkg.id
                }
                return
            }
            await MainActor.run {
                self.isWarm = true
                self.isLoadingPipeline = false
                self.warmStage = "\(pkg.id) warm — ready, generation starts instantly"
            }
            let pipeline = snap.pipeline
            let taesd = snap.taesd
            ContinuedProcessing.generation.submit(
                title: "Generating image",
                subtitle: "Step 0/\(steps)",
                totalUnits: Int64(steps),
                log: { recorder.logCell($0) })

            let runStart = Date()
            var failure = ""
            var images: [CGImage?] = []
            var cadence = PreviewCadence(minIntervalMs: 0)
            do {
                var config = PipelineConfiguration(prompt: prompt)
                config.negativePrompt = ""
                config.stepCount = steps
                config.seed = seed
                config.guidanceScale = spec.guidanceScale
                config.schedulerType = spec.scheduler == .lcm
                    ? .lcmScheduler : .dpmSolverMultistepScheduler
                config.useDenoisedIntermediates = true
                config.disableSafety = true

                images = try pipeline.generateImages(configuration: config) { progress in
                    let now = Date()
                    let elapsedMs = now.timeIntervalSince(runStart) * 1000
                    guard let taesd,
                          cadence.shouldDecode(nowMs: elapsedMs),
                          let latent = progress.currentLatentSamples.first,
                          let decoded = taesd.decode(latent: latent) else {
                        return true
                    }
                    let displayStep = min(progress.step + 1, steps)
                    recorder.savePNG(decoded.image, to: recorder
                        .runDir(cellLabel: "DEMO", promptIndex: 0, seed: seed)
                        .appendingPathComponent("preview-\(progress.step).png"))
                    let uiImage = UIImage(cgImage: decoded.image)
                    let blur = ProgressiveSharpness.blurRadius(step: displayStep, totalSteps: steps)
                    ContinuedProcessing.generation.update(
                        completedUnits: Int64(displayStep), totalUnits: Int64(steps),
                        subtitle: "Step \(displayStep)/\(steps)")
                    Task { @MainActor in
                        self.demoCanvas = uiImage
                        self.demoBlur = blur
                        self.demoFrameID += 1
                        self.demoCaption = "Forming… step \(displayStep)/\(steps)"
                    }
                    return true
                }
            } catch {
                failure = error.localizedDescription
            }
            let totalMs = Date().timeIntervalSince(runStart) * 1000
            let finalImage = images.first ?? nil
            if let finalImage {
                recorder.savePNG(finalImage, to: recorder
                    .runDir(cellLabel: "DEMO", promptIndex: 0, seed: seed)
                    .appendingPathComponent("final.png"))
            }
            recorder.logCell(String(format: "demo done: seed %d, total %.0f ms, final: %@%@",
                                    seed, totalMs, finalImage != nil ? "yes" : "no",
                                    failure.isEmpty ? "" : ", failure: \(failure)"))
            ContinuedProcessing.generation.finish(success: finalImage != nil)
            await MainActor.run {
                self.isDemoRunning = false
                self.demoShimmer = false
                self.stopDemoTimer()
                if let finalImage {
                    self.demoCanvas = UIImage(cgImage: finalImage)
                    self.demoBlur = 0
                    self.demoFrameID += 1
                    self.lastFinal = self.demoCanvas
                    self.demoCaption = String(format: "Done in %.1fs — seed %d", totalMs / 1000, seed)
                } else {
                    self.demoCaption = "Generation failed: \(failure)"
                }
            }
        }
    }

    private func startDemoTimer() {
        demoTimer?.invalidate()
        demoTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let started = self.demoStartedAt, self.isDemoRunning else { return }
                self.demoElapsedText = String(format: "%.1fs", Date().timeIntervalSince(started))
            }
        }
    }
    private func stopDemoTimer() { demoTimer?.invalidate(); demoTimer = nil }

    /// Seeded-noise frame for the instant canvas. Pure byte
    /// generation lives in SeededNoise (host-tested); this is only
    /// the bytes → UIImage wrap. 192² is plenty: it is shown heavily
    /// blurred and replaced within a step.
    nonisolated static func noiseUIImage(seed: UInt32, size: Int = 192) -> UIImage? {
        let bytes = SeededNoise.bytes(seed: seed, count: size * size * 3)
        var rgba = [UInt8](repeating: 255, count: size * size * 4)
        for px in 0..<(size * size) {
            rgba[px * 4] = bytes[px * 3]
            rgba[px * 4 + 1] = bytes[px * 3 + 1]
            rgba[px * 4 + 2] = bytes[px * 3 + 2]
        }
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(
                width: size, height: size,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                provider: provider, decode: nil,
                shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: image)
    }

    // MARK: - Cell run (secondary, Exp01 measurement)

    func cancelCell() { cancelRequested = true }

    func runCell() {
        guard !isBusy, let pkg = selectedPackage, let spec = selectedSpec else { return }
        let cell = CellSpec(candidateID: spec.id, steps: selectedSteps)
        isRunning = true
        cancelRequested = false
        lastFinal = nil
        statusLine = box.state().warmPackageID == spec.id
            ? "Running \(cell.label) on the warm pipeline…"
            : "Warming up, then running \(cell.label)…"
        recorder.logCell("cell start: \(cell.label) package \(spec.modelLabel), \(pkg.totalBytes) bytes on disk, TAESD: \(pkg.hasTAESD)")

        let recorder = self.recorder
        let box = self.box
        let steps = selectedSteps

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            let warm = await Self.ensureWarm(pkg: pkg, box: box, recorder: recorder)
            guard warm, let snap = box.snapshot(), snap.packageID == pkg.id else {
                recorder.logCell("cell \(cell.label) FAILED: pipeline not warm (\(box.state().error ?? "unknown"))")
                await MainActor.run {
                    self.isRunning = false
                    self.statusLine = "Pipeline load failed: \(box.state().error ?? "unknown")"
                }
                return
            }
            await MainActor.run {
                self.isWarm = true
                self.isLoadingPipeline = false
                self.statusLine = "Running \(cell.label)…"
            }
            let pipeline = snap.pipeline
            let taesd = snap.taesd
            let collector = StepCollector()

            var runIndex = 0
            cellLoop: for (promptIndex, prompt) in PromptSet.prompts.enumerated() {
                for seed in PromptSet.seeds {
                    let cancelled = await MainActor.run { self.cancelRequested }
                    if cancelled {
                        recorder.logCell("cell \(cell.label) cancelled by user after \(runIndex) runs")
                        break cellLoop
                    }
                    runIndex += 1
                    await MainActor.run {
                        self.progressText = "\(cell.label): prompt \(promptIndex + 1)/12, seed \(seed) (run \(runIndex)/36)"
                    }
                    recorder.markRunStarted(.init(
                        candidateID: spec.id, cellLabel: cell.label,
                        promptIndex: promptIndex, prompt: prompt, seed: seed,
                        steps: steps,
                        startedAt: ISO8601DateFormatter().string(from: Date())))

                    collector.reset()
                    var cadence = PreviewCadence()
                    let samplers = RunSamplers()
                    samplers.start()
                    let runStart = Date()
                    var failure = ""
                    var images: [CGImage?] = []
                    do {
                        var config = PipelineConfiguration(prompt: prompt)
                        config.negativePrompt = ""
                        config.stepCount = steps
                        config.seed = seed
                        config.guidanceScale = spec.guidanceScale
                        config.schedulerType = spec.scheduler == .lcm
                            ? .lcmScheduler : .dpmSolverMultistepScheduler
                        config.useDenoisedIntermediates = true
                        config.disableSafety = true

                        images = try pipeline.generateImages(configuration: config) { progress in
                            let now = Date()
                            collector.lock.lock()
                            collector.callbackTimes.append((progress.step, now))
                            let elapsedMs = now.timeIntervalSince(runStart) * 1000
                            let should = taesd != nil && cadence.shouldDecode(nowMs: elapsedMs)
                            collector.lock.unlock()
                            if should, let taesd,
                               let latent = progress.currentLatentSamples.first,
                               let decoded = taesd.decode(latent: latent) {
                                collector.lock.lock()
                                collector.taesdTimesMs.append(decoded.ms)
                                collector.previewsDecoded += 1
                                if collector.firstPreviewAt == nil {
                                    collector.firstPreviewAt = now
                                }
                                collector.lock.unlock()
                                if seed == PromptSet.seeds[0] {
                                    recorder.savePNG(decoded.image, to: recorder
                                        .runDir(cellLabel: cell.label, promptIndex: promptIndex, seed: seed)
                                        .appendingPathComponent("preview-\(progress.step).png"))
                                }
                                let uiImage = UIImage(cgImage: decoded.image)
                                Task { @MainActor in self.lastPreview = uiImage }
                            }
                            return true
                        }
                    } catch {
                        failure = error.localizedDescription
                    }
                    let totalMs = Date().timeIntervalSince(runStart) * 1000
                    let (peak, thermal) = samplers.stop()

                    collector.lock.lock()
                    let callbacks = collector.callbackTimes
                    let taesdTimes = collector.taesdTimesMs
                    let previews = collector.previewsDecoded
                    let firstPreview = collector.firstPreviewAt
                    collector.lock.unlock()

                    var stepTimes: [Double] = []
                    var prev = runStart
                    for entry in callbacks {
                        stepTimes.append(entry.at.timeIntervalSince(prev) * 1000)
                        prev = entry.at
                    }
                    let finalImage = images.first ?? nil
                    if let finalImage {
                        recorder.savePNG(finalImage, to: recorder
                            .runDir(cellLabel: cell.label, promptIndex: promptIndex, seed: seed)
                            .appendingPathComponent("final.png"))
                        let uiImage = UIImage(cgImage: finalImage)
                        await MainActor.run { self.lastFinal = uiImage }
                    }
                    let record = RunRecord(
                        candidateID: spec.id, cellLabel: cell.label,
                        promptIndex: promptIndex, prompt: prompt, seed: seed,
                        steps: steps,
                        runKind: runIndex == 1 ? "cold" : "warm",
                        ttfpMs: firstPreview.map { $0.timeIntervalSince(runStart) * 1000 } ?? -1,
                        stepTimesMs: stepTimes, taesdDecodeTimesMs: taesdTimes,
                        previewsDecoded: previews,
                        finalDecodeMs: max(0, totalMs - stepTimes.reduce(0, +)),
                        totalMs: totalMs, peakFootprintBytes: peak,
                        thermalSummary: ThermalSummary.summarize(thermal),
                        producedImage: finalImage != nil,
                        failure: failure)
                    recorder.appendRecord(record)
                    recorder.clearMarker()
                    await MainActor.run { self.completedRuns = recorder.loadRecords().count }
                }
            }
            // Build 4: the pipeline stays resident after the cell —
            // no unloadResources() (that was Build 3's per-run load
            // shape). It is only unloaded on package change.
            recorder.logCell("cell done: \(cell.label) (pipeline kept warm)")
            await MainActor.run {
                self.isRunning = false
                self.statusLine = "Cell \(cell.label) finished."
                self.progressText = ""
            }
        }
    }
}
