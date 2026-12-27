import Foundation
import CoreML
import StableDiffusion
import UIKit

/// Experiment 01 harness engine — Build 7.
///
/// Build 7 changes (André's orders 2026-12-27: "generating within
/// 20 s of a cold install", plus per-file export):
///  - GPU-FIRST BRIDGE (BridgeStateMachine in Exp01Core pins the
///    transitions): stage 0 loads the pipeline with .cpuAndGPU —
///    Metal compiles in seconds where a cold ANE compile of the
///    623 MB UNet cannot reach 20 s on the A15 — and the app is
///    ready-to-generate when GPU stage 1 lands. load_gpu_ready_ms
///    on the LOAD record is load start → that moment, the figure
///    the 20 s goal is judged on. The ANE pipeline then warms in
///    the BACKGROUND (first completed generation, or 20 s idle):
///    the GPU pipeline is UNLOADED FIRST and only then does the
///    ANE staged load (Build 6's, unchanged) run — the two UNets
///    are never resident together, because ~930 MB of weights per
///    pipeline plus activations would peak far above the proven
///    single-pipeline load peak on the 4 GB phone. A Generate
///    tapped during the swap ABORTS it (GPU reloads in seconds,
///    the tap generates there; the ANE compile cache persists so
///    the next warm is faster), a generation already running
///    finishes on the pipeline it started, and an ANE-load
///    failure degrades to staying on GPU with a clear log line —
///    never a crash, never a retry loop.
///  - load_cold on the LOAD record: true only when the launch
///    found an empty results store (genuine first launch), so a
///    delete + reinstall test is provably cold.
///  - EXPORT: the results zip is REMOVED (André: the PNGs blew
///    past the 25 MB chat upload limit). The Results section now
///    shares runs.csv and cell-log.txt individually, in place;
///    every tap confirms visibly, including the empty-file case.
///  - VAEEncoder: verified NOT shipped by either bundled package
///    (A1/A2 carry TextEncoder/Unet/VAEDecoder only), so the
///    vendored init already creates no encoder and stage 2 never
///    loads one — nothing to exclude.
///
/// Experiment 01 harness engine — Build 6.
///
/// Build 6 changes (André's order 2026-12-27, after Build 5
/// passed on his iPhone 13 but warm-up took ~70 s):
///  - PARALLEL load: the vendored pipeline gained staged loaders
///    (loadStage1Resources / loadStage2Resources) that load the
///    independent components concurrently instead of upstream's
///    strict sequence, reporting each component's duration.
///  - STAGED warm-up: stage 1 (text encoder + UNet, TAESD
///    alongside) makes the app ready-to-generate; stage 2 (VAE
///    decoder) loads in the background immediately after, and a
///    Generate that reaches final decode first WAITS for the VAE
///    inside the vendored decodeToImages() — never fails.
///  - Per-component timing everywhere: cell log lines for both
///    stages and load_stage1_ms / load_stage2_ms /
///    load_components_ms columns on the LOAD run record, against
///    Build 5's ~70 s single figure.
///  - The load marker still brackets stage 1 (cleared when it
///    lands), Retry re-runs the whole staged load, BGContinued
///    completes at ready-to-generate, and the footprint sampler
///    runs until stage 2 settles so the recorded peak covers the
///    parallel spike.
///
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
///     Build 4 deviation, closed in Build 6: the vendored
///     pipeline's loadResources() was a single monolithic call, so
///     the marker bracketed the whole load with no per-component
///     breakdown. Build 6 forked the vendored loader (staged
///     parallel loaders with per-component callbacks), and the
///     marker now brackets stage 1 — the part that must complete
///     before the app is usable.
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
        // Build 6 staged load: loadInProgress tracks STAGE 1 only
        // (the pipeline is generatable the moment it clears).
        // Stage 2 (VAE) runs in the background afterwards; its
        // state is tracked separately, and every load carries a
        // generation number so a superseded load's stage-2
        // completion (package switched mid-load) can be told apart
        // from the current one and ignored.
        private(set) var stage2InProgress = false
        private(set) var stage2Error: String?
        private var loadGeneration = 0
        // Build 7 bridge state: the state machine (transitions
        // pinned host-side in Exp01Core), which pipeline kind the
        // stored pipeline is, the swap-abort flag a Generate sets
        // during warmingANE, and the in-flight bridge's load
        // context (timings + sampler + cold flag) that the LOAD
        // record is eventually written from.
        private var bridge = BridgeStateMachine()
        private(set) var activeKind: PipelineKind?
        private var abortSwap = false
        private var bridgeContext: BridgeLoadContext?

        /// Begin a load; returns its generation number.
        @discardableResult
        func beginLoad(packageID: String) -> Int {
            lock.lock()
            loadInProgress = true
            loadError = nil
            stage2InProgress = false
            stage2Error = nil
            self.packageID = packageID
            loadGeneration += 1
            let generation = loadGeneration
            lock.unlock()
            return generation
        }
        func store(pipeline: StableDiffusionPipeline, taesd: TAESDPreviewDecoder?,
                   kind: PipelineKind) {
            lock.lock()
            self.pipeline = pipeline
            self.taesd = taesd
            self.activeKind = kind
            loadInProgress = false
            lock.unlock()
        }
        func failLoad(_ message: String) {
            lock.lock()
            loadInProgress = false
            loadError = message
            pipeline = nil
            taesd = nil
            activeKind = nil
            bridge.send(.gpuLoadFailed)
            lock.unlock()
        }

        // MARK: Build 7 bridge plumbing

        func bridgePhase() -> BridgePhase {
            lock.lock(); defer { lock.unlock() }
            return bridge.phase
        }
        /// Send an event to the bridge machine; returns the new
        /// phase. Invalid events are no-ops by design.
        @discardableResult
        func bridgeSend(_ event: BridgeEvent) -> BridgePhase {
            lock.lock(); defer { lock.unlock() }
            return bridge.send(event)
        }
        /// A Generate arrived during warmingANE: tell the machine
        /// (warmingANE → loadingGPU) and flag the warm task to
        /// discard its ANE attempt at the next stage boundary and
        /// reload the GPU pipeline instead.
        func requestSwapAbort() {
            lock.lock(); defer { lock.unlock() }
            guard bridge.phase == .warmingANE else { return }
            bridge.send(.generateRequestedWhileWarming)
            abortSwap = true
        }
        func swapAbortRequested() -> Bool {
            lock.lock(); defer { lock.unlock() }
            return abortSwap
        }
        /// Remove the stored pipeline so the ANE warm can load into
        /// a single-pipeline memory budget. The TAESD decoder STAYS
        /// stored (it is shared by both pipeline kinds and is not
        /// part of the swap). Bumps the load generation so the GPU
        /// pipeline's background stage-2 task recognises itself as
        /// superseded. Returns the removed pipeline for unloading.
        func takeActivePipelineForSwap() -> StableDiffusionPipeline? {
            lock.lock(); defer { lock.unlock() }
            let old = pipeline
            pipeline = nil
            activeKind = nil
            loadInProgress = true
            abortSwap = false
            loadGeneration += 1
            return old
        }
        func isCurrentGeneration(_ generation: Int) -> Bool {
            lock.lock(); defer { lock.unlock() }
            return generation == loadGeneration
        }
        func setBridgeContext(_ context: BridgeLoadContext?) {
            lock.lock(); defer { lock.unlock() }
            bridgeContext = context
        }
        func currentBridgeContext() -> BridgeLoadContext? {
            lock.lock(); defer { lock.unlock() }
            return bridgeContext
        }
        /// The TAESD decoder currently stored (shared across the
        /// swap — takeActivePipelineForSwap deliberately keeps it).
        func currentTAESD() -> TAESDPreviewDecoder? {
            lock.lock(); defer { lock.unlock() }
            return taesd
        }
        /// The launch's gpu-ready figure, remembered so a re-warm
        /// after an abort can carry it into its own record.
        private var lastGpuReadyMsValue: Double = -1
        func rememberGpuReadyMs(_ ms: Double) {
            lock.lock(); defer { lock.unlock() }
            lastGpuReadyMsValue = ms
        }
        func lastGpuReadyMs() -> Double {
            lock.lock(); defer { lock.unlock() }
            return lastGpuReadyMsValue
        }
        /// Mark stage 2 running for `generation`. False when the
        /// generation is no longer current (superseded load).
        func beginStage2(generation: Int) -> Bool {
            lock.lock(); defer { lock.unlock() }
            guard generation == loadGeneration else { return false }
            stage2InProgress = true
            stage2Error = nil
            return true
        }
        /// Settle stage 2 for `generation`. False when superseded —
        /// the caller then skips its record/log writes.
        func finishStage2(generation: Int, error: String?) -> Bool {
            lock.lock(); defer { lock.unlock() }
            guard generation == loadGeneration else { return false }
            stage2InProgress = false
            stage2Error = error
            return true
        }
        func currentGeneration() -> Int {
            lock.lock(); defer { lock.unlock() }
            return loadGeneration
        }
        /// The package the current load/bridge belongs to (set by
        /// beginLoad, kept across the swap).
        func loadPackageID() -> String? {
            lock.lock(); defer { lock.unlock() }
            return packageID
        }
        func stage2State() -> (inProgress: Bool, error: String?) {
            lock.lock(); defer { lock.unlock() }
            return (stage2InProgress, stage2Error)
        }
        func snapshot() -> (pipeline: StableDiffusionPipeline, taesd: TAESDPreviewDecoder?, packageID: String, kind: PipelineKind)? {
            lock.lock(); defer { lock.unlock() }
            guard let pipeline, let packageID, let activeKind else { return nil }
            return (pipeline, taesd, packageID, activeKind)
        }
        func state() -> (warmPackageID: String?, loading: Bool, error: String?) {
            lock.lock(); defer { lock.unlock() }
            return (pipeline != nil ? packageID : nil, loadInProgress, loadError)
        }
        func clear() -> StableDiffusionPipeline? {
            lock.lock(); defer { lock.unlock() }
            let old = pipeline
            pipeline = nil; taesd = nil; packageID = nil; loadError = nil
            activeKind = nil
            stage2InProgress = false; stage2Error = nil
            abortSwap = false
            bridgeContext = nil
            bridge.send(.reset)
            loadGeneration += 1   // invalidate any pending stage 2 / warm
            return old
        }
    }

    /// Everything one bridge load accumulates before its LOAD
    /// record can be written: when it started, whether the launch
    /// was cold, the footprint sampler running across the WHOLE
    /// bridge window (GPU load → swap → ANE settle — the brief's
    /// peak must cover the swap), the GPU-ready figure, and the
    /// ANE staged-load breakdown. Created by the stage-0 load,
    /// consumed by whichever path settles the bridge (ANE warm
    /// success / failure / abort) and writes the record. A re-warm
    /// after an abort gets a fresh context whose sampler covers
    /// the warm window only; it carries the original gpuReadyMs
    /// forward so the figure is never lost.
    final class BridgeLoadContext {
        let packageID: String
        let loadStart: Date
        let cold: Bool
        let sampler: LoadFootprintSampler
        var gpuReadyMs: Double = -1
        var aneStage1Ms: Double = -1
        var aneStage2Ms: Double = -1
        let aneBook = LoadTimingBook()
        init(packageID: String, loadStart: Date, cold: Bool,
             sampler: LoadFootprintSampler) {
            self.packageID = packageID
            self.loadStart = loadStart
            self.cold = cold
            self.sampler = sampler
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
    /// Build 7: candidate whose BACKGROUND ANE WARM was recovered
    /// as killed at launch. The GPU bridge still pre-warms (the
    /// app was already generating when it died), but the ANE warm
    /// is paused for this candidate for this launch only — no
    /// warm crash-loop; the next clean launch warms again.
    private var aneWarmKilledCandidateID: String? = nil
    private var aneWarmSuppressionLogged = false
    /// The 20 s idle trigger for the ANE warm, armed at GPU-ready.
    private var aneIdleTask: Task<Void, Never>? = nil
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
            if recovered.phase == "ane" {
                // Build 7: the previous process ended during the
                // BACKGROUND ANE warm — the GPU bridge was already
                // serving generations. Do NOT block the pre-warm;
                // only pause this candidate's ANE warm for this
                // launch (see aneWarmKilledCandidateID).
                aneWarmKilledCandidateID = recovered.candidateID
                recorder.logCell("ANE warm paused for \(recovered.candidateID) this launch: previous launch ended during the warm (marker recovered) — GPU bridge only; relaunch to retry the warm")
            } else {
                recoveredLoadCandidateID = recovered.candidateID
                warmFailure = recovered.killedLoadRecord().failure
                warmStage = "Previous load was killed — not auto-retrying"
            }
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
        aneIdleTask?.cancel()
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

    // MARK: - Results export (Build 7: per-file shares, no zip)

    enum FileExportOutcome {
        case ready(url: URL, bytes: Int64)
        case unavailable(String)
    }

    /// One-tap share of ONE results file (runs.csv or
    /// cell-log.txt), in place. Reads only what RunRecorder finds
    /// on disk, so it works from a cold launch before any new run
    /// in this session. A missing/empty file is an explicit
    /// outcome with an honest message — never a silent no-op
    /// (André's diagnostics rule: every export control confirms
    /// visibly). The Builds 1–6 zip export is gone entirely:
    /// the generated PNGs bloated it past the chat upload limit.
    func exportResultsFile(_ file: ResultsFile) -> FileExportOutcome {
        if let found = recorder.resultsFile(file) {
            return .ready(url: found.url, bytes: found.bytes)
        }
        switch file {
        case .runsCSV:
            return .unavailable("No runs.csv yet — it is written after the first recorded run or load. Nothing was shared.")
        case .cellLog:
            return .unavailable("No cell-log.txt yet — it is written as soon as the app logs its first line. Nothing was shared.")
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
    // Internal (not private) because BridgeLoadContext — also
    // nested here — stores one and takes one in its init; a
    // private type cannot appear in an internal member's signature.
    final class LoadFootprintSampler {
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
    /// previous attempt was recovered as killed at launch. Build 7:
    /// Retry re-runs the FULL bridge (GPU stage 0 → ANE warm).
    func retryPrewarm() {
        recoveredLoadCandidateID = nil
        warmFailure = nil
        startPrewarm()
    }

    func startPrewarm() {
        guard let pkg = selectedPackage else { return }
        let state = box.state()
        if state.loading || state.warmPackageID == pkg.id { return }
        aneIdleTask?.cancel()
        isLoadingPipeline = true
        isWarm = false
        warmFailure = nil
        warmStage = "Loading \(pkg.id) — GPU bridge first…"
        warmStartedAt = Date()
        warmElapsedText = "0.0s"
        startWarmTimer()
        recorder.logCell("prewarm start: \(pkg.id) \(pkg.spec.modelLabel) (Build 7 GPU-first bridge, cold launch: \(recorder.isColdLaunch))")
        let box = self.box
        let recorder = self.recorder
        Task.detached(priority: .userInitiated) { [weak self] in
            let ok = await Self.performBridgeLoad(pkg: pkg, box: box, recorder: recorder)
            guard let self else { return }
            if ok {
                await MainActor.run {
                    self.isWarm = true
                    self.armAneIdleTimer(pkg: pkg)
                }
            } else if box.bridgePhase() != .failed {
                // Superseded by a newer load (package switch): it
                // narrates itself; leave the UI alone.
                return
            } else {
                await MainActor.run {
                    self.isLoadingPipeline = false
                    self.stopWarmTimer()
                    self.warmFailure = box.state().error ?? "pipeline load failed"
                    self.warmStage = "Load failed"
                }
                return
            }
            // Watch the bridge phases and narrate them until the
            // bridge settles (ANE resident / degraded / failed) or
            // the package changes under us. The phase text is the
            // in-app visibility André asked for: GPU-ready is NOT
            // "fully warm", and the swap gap says what it is.
            var lastPhase: BridgePhase = .loadingGPU
            var phaseStartedAt = Date()
            while true {
                try? await Task.sleep(nanoseconds: 200_000_000)
                if box.loadPackageID() != pkg.id {
                    return  // a newer load owns the box; it narrates itself
                }
                let phase = box.bridgePhase()
                if phase != lastPhase {
                    lastPhase = phase
                    phaseStartedAt = Date()
                    await MainActor.run { self.warmStartedAt = phaseStartedAt }
                }
                let warmSuppressed = await MainActor.run { self.aneWarmKilledCandidateID == pkg.id }
                let done: Bool
                switch phase {
                case .loadingGPU:
                    done = false
                    await MainActor.run {
                        self.isLoadingPipeline = true
                        self.warmStage = "Loading \(pkg.id) — GPU bridge first…"
                    }
                case .readyGPU:
                    // With the warm paused (killed-warm recovery)
                    // the bridge never leaves readyGPU this launch —
                    // narrate once and stop watching.
                    done = warmSuppressed
                    await MainActor.run {
                        self.isLoadingPipeline = false
                        self.isWarm = true
                        self.warmStage = warmSuppressed
                            ? "\(pkg.id) ready on GPU — ANE warm paused this launch (previous warm was killed; relaunch to retry)"
                            : "\(pkg.id) ready on GPU — generation is live; ANE pipeline warming in the background"
                    }
                case .warmingANE:
                    done = false
                    await MainActor.run {
                        self.isLoadingPipeline = true
                        self.warmStage = "Swapping to the ANE pipeline… (GPU unloaded; a Generate tap falls back to GPU)"
                    }
                case .recoveringGPU:
                    done = false
                    await MainActor.run {
                        self.isLoadingPipeline = true
                        self.warmStage = "ANE warm failed — restoring the GPU pipeline…"
                    }
                case .readyANE:
                    done = true
                    await MainActor.run {
                        self.isLoadingPipeline = false
                        self.stopWarmTimer()
                        self.isWarm = true
                        self.warmStage = "\(pkg.id) fully warm — ANE pipeline resident"
                    }
                case .degradedGPU:
                    done = true
                    await MainActor.run {
                        self.isLoadingPipeline = false
                        self.stopWarmTimer()
                        self.isWarm = true
                        self.warmStage = "\(pkg.id) ready on GPU — ANE warm failed, staying on GPU this launch (see cell log)"
                    }
                case .failed:
                    done = true
                    await MainActor.run {
                        self.isLoadingPipeline = false
                        self.stopWarmTimer()
                        self.warmFailure = box.state().error ?? "pipeline load failed"
                        self.warmStage = "Load failed"
                    }
                case .idle:
                    done = true
                }
                if done { return }
            }
        }
    }

    /// Arm the 20 s idle trigger for the ANE warm. If the user is
    /// mid-generation when it fires it does nothing — the
    /// generation-completed hook fires the warm instead.
    private func armAneIdleTimer(pkg: DiscoveredPackage) {
        aneIdleTask?.cancel()
        aneIdleTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 20_000_000_000)
            guard let self, !Task.isCancelled else { return }
            await MainActor.run {
                if !self.isBusy {
                    self.startAneWarm(trigger: .idleTimeout, pkg: pkg)
                }
            }
        }
    }

    /// Called whenever a demo/cell activity fully completes (the
    /// engine's busy flag clears). On the GPU pipeline this is the
    /// ANE warm's primary trigger.
    func noteGenerationActivityCompleted() {
        guard let pkg = selectedPackage,
              box.snapshot()?.packageID == pkg.id else { return }
        startAneWarm(trigger: .generationCompleted, pkg: pkg)
    }

    /// Begin the background ANE warm if the bridge is in readyGPU
    /// and this candidate's warm is not paused (killed-warm
    /// recovery). The state machine arbitrates: if the phase is
    /// not readyGPU the event is a no-op and no task is launched.
    private func startAneWarm(trigger: BridgeEvent, pkg: DiscoveredPackage) {
        // The warm target must be the pipeline actually resident
        // (a stale idle timer for a previous package must not
        // start a warm for the wrong package).
        guard box.snapshot()?.packageID == pkg.id else { return }
        guard aneWarmKilledCandidateID != pkg.id else {
            if !aneWarmSuppressionLogged {
                aneWarmSuppressionLogged = true
                recorder.logCell("ANE warm not started for \(pkg.id): paused this launch (previous launch ended during the warm)")
            }
            return
        }
        guard box.bridgeSend(trigger) == .warmingANE else { return }
        recorder.logCell("ANE warm triggered (\(trigger == .generationCompleted ? "generation completed" : "20 s idle")) for \(pkg.id)")
        let box = self.box
        let recorder = self.recorder
        Task.detached(priority: .utility) {
            await Self.performAneWarm(pkg: pkg, box: box, recorder: recorder)
        }
    }

    /// Stage 0 of the bridge: load the pipeline with GPU compute
    /// units and make the app ready-to-generate on it. Writes the
    /// load marker (phase "gpu", flushed) BEFORE the load; clears
    /// it when GPU stage 1 lands. Returns true at GPU-ready — the
    /// ANE warm continues in the background under the bridge
    /// context created here, and the LOAD record is written by
    /// whichever path settles the bridge (see performAneWarm); a
    /// stage-0 failure writes a "load-failed" record immediately.
    nonisolated static func performBridgeLoad(pkg: DiscoveredPackage,
                                              box: PipelineBox,
                                              recorder: RunRecorder) async -> Bool {
        if box.snapshot()?.packageID == pkg.id,
           box.bridgePhase().activeKind != nil { return true }
        let generation = box.beginLoad(packageID: pkg.id)
        // A fresh bridge load restarts the machine — the box may
        // still hold a previous package's terminal phase (the
        // ensureWarm cross-package path reaches here without a
        // clear()).
        box.bridgeSend(.reset)
        box.bridgeSend(.start)
        let footprintBefore = physFootprintBytes()
        recorder.markLoadStarted(LoadMarker(
            candidateID: pkg.id,
            startedAt: ISO8601DateFormatter().string(from: Date()),
            footprintBeforeBytes: footprintBefore,
            phase: "gpu"))
        ContinuedProcessing.load.submit(
            title: "Warming up DraftSpike",
            subtitle: "Loading \(pkg.id) model (GPU first)…",
            totalUnits: 100,
            log: { recorder.logCell($0) })
        ContinuedProcessing.load.stateProvider = {
            let phase = box.bridgePhase()
            return (active: phase == .loadingGPU,
                    finished: phase.activeKind != nil)
        }
        let loadStart = Date()
        // The footprint sampler runs from here until the bridge
        // SETTLES (ANE resident / degraded / abort-restored) — the
        // recorded peak covers the GPU load AND the swap window.
        let sampler = LoadFootprintSampler()
        sampler.start()
        let context = BridgeLoadContext(packageID: pkg.id, loadStart: loadStart,
                                        cold: recorder.isColdLaunch, sampler: sampler)
        box.setBridgeContext(context)
        let book = LoadTimingBook()
        do {
            let pipeline = try makePipeline(pkg: pkg, units: .cpuAndGPU)

            // GPU stage 1: TE + UNet in parallel, TAESD alongside —
            // the same split as the ANE load, so "ready" means the
            // same thing on both pipeline kinds.
            let taesdStart = Date()
            let taesdTask = Task.detached(priority: .userInitiated) {
                pkg.hasTAESD
                    ? TAESDPreviewDecoder(packageURL: pkg.url,
                                          modelName: pkg.spec.taesdModelName)
                    : nil
            }
            let stage1Start = Date()
            try pipeline.loadStage1Resources { timing in
                if let component = LoadComponent.fromVendoredName(timing.component) {
                    book.record(component, ms: timing.milliseconds)
                }
            }
            let taesd = await taesdTask.value
            if pkg.hasTAESD {
                book.record(.taesd, ms: Date().timeIntervalSince(taesdStart) * 1000)
            }
            let gpuStage1Ms = Date().timeIntervalSince(stage1Start) * 1000
            let gpuReadyMs = Date().timeIntervalSince(loadStart) * 1000
            context.gpuReadyMs = gpuReadyMs
            box.rememberGpuReadyMs(gpuReadyMs)

            // A package switch mid-load supersedes this load: drop
            // what we built and let the newer load own the box.
            guard box.isCurrentGeneration(generation) else {
                pipeline.unloadResources()
                _ = sampler.stop()
                if box.currentBridgeContext() === context {
                    box.setBridgeContext(nil)
                }
                recorder.logCell("GPU bridge load for \(pkg.id) superseded by a newer load — discarded")
                return false
            }
            box.store(pipeline: pipeline, taesd: taesd, kind: .gpu)
            box.bridgeSend(.gpuLoadSucceeded)
            recorder.clearLoadMarker()
            let footprintGPU = physFootprintBytes()
            recorder.logCell(String(format: "pipeline GPU bridge READY: gpu_ready %.0f ms (stage 1 %.0f ms) [%@], footprint before %d, after GPU stage 1 %d bytes — generation is LIVE on GPU; ANE warm will follow in the background", gpuReadyMs, gpuStage1Ms, book.formatted(), footprintBefore, footprintGPU))
            ContinuedProcessing.load.update(completedUnits: 100, totalUnits: 100,
                                            subtitle: "\(pkg.id) ready (GPU)")
            ContinuedProcessing.load.finish(success: true)

            // GPU stage 2 (VAE decoder) in the background — a
            // generation that reaches final decode first waits for
            // it inside the vendored decodeToImages(), as in
            // Build 6. Log-only; the bridge's LOAD record is the
            // warm path's job. Superseded by the swap (which bumps
            // the generation), it skips quietly.
            Task.detached(priority: .utility) {
                let stage2Start = Date()
                do {
                    try pipeline.loadStage2Resources { timing in
                        if let component = LoadComponent.fromVendoredName(timing.component) {
                            book.record(component, ms: timing.milliseconds)
                        }
                    }
                    if box.isCurrentGeneration(generation) {
                        recorder.logCell(String(format: "pipeline GPU stage 2 OK (VAE resident on GPU pipeline): %.0f ms", Date().timeIntervalSince(stage2Start) * 1000))
                    }
                } catch {
                    if box.isCurrentGeneration(generation) {
                        recorder.logCell("pipeline GPU stage 2 FAILED: \(error.localizedDescription) — the VAE load is retried at first decode")
                    }
                }
            }
            return true
        } catch {
            // Superseded mid-load (package switch): the newer load
            // owns the box, the marker and the failure surface —
            // discard quietly rather than failing its load.
            guard box.isCurrentGeneration(generation) else {
                _ = sampler.stop()
                if box.currentBridgeContext() === context {
                    box.setBridgeContext(nil)
                }
                recorder.logCell("GPU bridge load for \(pkg.id) superseded — its failure (\(error.localizedDescription)) discarded with it")
                return false
            }
            let loadMs = Date().timeIntervalSince(loadStart) * 1000
            let peakDuringLoad = sampler.stop()
            recorder.clearLoadMarker()
            recorder.logCell("pipeline GPU bridge load FAILED (stage 0): \(error.localizedDescription)")
            recorder.appendRecord(RunRecord(
                candidateID: pkg.id, cellLabel: "LOAD-\(pkg.id)",
                promptIndex: -1, prompt: "", seed: 0, steps: 0,
                runKind: "load-failed", ttfpMs: -1, stepTimesMs: [],
                taesdDecodeTimesMs: [], previewsDecoded: 0,
                finalDecodeMs: 0, totalMs: loadMs,
                peakFootprintBytes: peakDuringLoad,
                thermalSummary: "", producedImage: false,
                failure: "GPU bridge load failed (stage 0): \(error.localizedDescription)",
                loadComponentMs: book.formatted(),
                loadGpuReadyMs: -1, loadCold: context.cold))
            box.setBridgeContext(nil)
            box.failLoad(error.localizedDescription)
            ContinuedProcessing.load.finish(success: false)
            return false
        }
    }

    /// Build a pipeline for a package with the given compute
    /// units. reduceMemory stays FALSE (Build 5): loaded models
    /// stay loaded. Safety disabled and no ControlNet, as before.
    nonisolated static func makePipeline(pkg: DiscoveredPackage,
                                         units: MLComputeUnits) throws -> StableDiffusionPipeline {
        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = units
        return try StableDiffusionPipeline(
            resourcesAt: pkg.url, controlNet: [],
            configuration: mlConfig, disableSafety: true,
            reduceMemory: false)
    }

    /// The background ANE warm. Runs only in phase warmingANE
    /// (startAneWarm sent the trigger). Sequence — the memory
    /// design is the point:
    ///   1. Marker (phase "ane") written, GPU pipeline taken out
    ///      of the box and UNLOADED. Only now does the ANE load
    ///      start: peak during the warm = ONE pipeline's load over
    ///      the app baseline, the proven Build 6 shape.
    ///   2. ANE staged load (Build 6 split, per-component timing
    ///      into the bridge context's book). Abort is checked at
    ///      the stage-1 boundary: if a Generate arrived, the ANE
    ///      attempt is discarded and the GPU pipeline reloads.
    ///   3. ANE stage 1 lands → stored as active, phase readyANE,
    ///      marker cleared; stage 2 (VAE) finishes in a sub-task
    ///      that writes the LOAD record (Build 6 pattern — a kill
    ///      during stage 2 still leaves the stage-1 log line).
    ///   4. ANE load throws → phase recoveringGPU → GPU pipeline
    ///      reloaded and stored → degradedGPU, LOAD record carries
    ///      the failure and the "staying on GPU" verdict. A GPU
    ///      reload failure is the only path to box.failLoad.
    nonisolated static func performAneWarm(pkg: DiscoveredPackage,
                                           box: PipelineBox,
                                           recorder: RunRecorder) async {
        guard box.bridgePhase() == .warmingANE else {
            // A Generate tap aborted the swap BEFORE this task
            // started (phase already back to loadingGPU) — but the
            // GPU pipeline never left the box, so settle the
            // machine back to readyGPU and let the tap generate.
            if box.bridgePhase() == .loadingGPU, box.snapshot() != nil {
                box.bridgeSend(.gpuLoadSucceeded)
                recorder.logCell("ANE warm aborted before it started — GPU pipeline still resident, nothing to restore")
            }
            return
        }
        // The bridge context from stage 0 (sampler still running);
        // a re-warm after an abort has none — make a warm-window
        // context carrying the original gpu-ready figure forward.
        let context: BridgeLoadContext
        let isRewarm: Bool
        if let existing = box.currentBridgeContext(), existing.packageID == pkg.id {
            context = existing
            isRewarm = false
        } else {
            let s = LoadFootprintSampler()
            s.start()
            context = BridgeLoadContext(packageID: pkg.id, loadStart: Date(),
                                        cold: false, sampler: s)
            context.gpuReadyMs = box.lastGpuReadyMs()
            box.setBridgeContext(context)
            isRewarm = true
        }
        recorder.markLoadStarted(LoadMarker(
            candidateID: pkg.id,
            startedAt: ISO8601DateFormatter().string(from: Date()),
            footprintBeforeBytes: physFootprintBytes(),
            phase: "ane"))
        let gpuPipeline = box.takeActivePipelineForSwap()
        let swapGeneration = box.currentGeneration()
        if let gpuPipeline {
            gpuPipeline.unloadResources()
        }
        recorder.logCell("ANE warm: GPU pipeline unloaded — loading the ANE pipeline (staged, single-pipeline memory budget)")

        // Shared GPU-restore path for the abort and failure exits.
        func restoreGPU(reason: String, aneError: String?) async -> Bool {
            do {
                let gpu = try makePipeline(pkg: pkg, units: .cpuAndGPU)
                try gpu.loadStage1Resources()
                guard box.isCurrentGeneration(swapGeneration) else {
                    gpu.unloadResources()
                    return false
                }
                // TAESD stayed in the box across the swap; re-store
                // with the box's current decoder.
                box.store(pipeline: gpu, taesd: box.currentTAESD(), kind: .gpu)
                box.bridgeSend(.gpuLoadSucceeded)
                recorder.clearLoadMarker()
                // GPU VAE back in the background (wait-at-decode
                // covers the gap), log-only.
                Task.detached(priority: .utility) {
                    try? gpu.loadStage2Resources()
                }
                let totalMs = Date().timeIntervalSince(context.loadStart) * 1000
                let peak = context.sampler.stop()
                recorder.logCell("ANE warm \(reason) — GPU pipeline restored and active; \(aneError.map { "ANE error: \($0)" } ?? "the swap was aborted by a Generate tap")")
                recorder.appendRecord(RunRecord(
                    candidateID: pkg.id, cellLabel: "LOAD-\(pkg.id)",
                    promptIndex: -1, prompt: "", seed: 0, steps: 0,
                    runKind: "load", ttfpMs: -1, stepTimesMs: [],
                    taesdDecodeTimesMs: [], previewsDecoded: 0,
                    finalDecodeMs: 0, totalMs: totalMs,
                    peakFootprintBytes: peak,
                    thermalSummary: "", producedImage: false,
                    failure: "GPU-first bridge: GPU ready in "
                        + String(format: "%.0f ms; ANE warm %@ — staying on the GPU pipeline%@",
                                 context.gpuReadyMs, reason,
                                 aneError.map { " (ANE load failed: \($0))" } ?? ""),
                    loadStage1Ms: context.aneStage1Ms,
                    loadStage2Ms: context.aneStage2Ms,
                    loadComponentMs: context.aneBook.formatted(),
                    loadGpuReadyMs: context.gpuReadyMs,
                    loadCold: context.cold))
                box.setBridgeContext(nil)
                return true
            } catch {
                let peak = context.sampler.stop()
                recorder.clearLoadMarker()
                recorder.logCell("GPU restore after ANE warm \(reason) FAILED: \(error.localizedDescription)")
                recorder.appendRecord(RunRecord(
                    candidateID: pkg.id, cellLabel: "LOAD-\(pkg.id)",
                    promptIndex: -1, prompt: "", seed: 0, steps: 0,
                    runKind: "load-failed", ttfpMs: -1, stepTimesMs: [],
                    taesdDecodeTimesMs: [], previewsDecoded: 0,
                    finalDecodeMs: 0,
                    totalMs: Date().timeIntervalSince(context.loadStart) * 1000,
                    peakFootprintBytes: peak,
                    thermalSummary: "", producedImage: false,
                    failure: "GPU restore failed after ANE warm \(reason): \(error.localizedDescription)",
                    loadGpuReadyMs: context.gpuReadyMs,
                    loadCold: context.cold))
                box.setBridgeContext(nil)
                box.failLoad(error.localizedDescription)
                return false
            }
        }

        do {
            let ane = try makePipeline(pkg: pkg, units: .cpuAndNeuralEngine)
            let stage1Start = Date()
            try ane.loadStage1Resources { timing in
                if let component = LoadComponent.fromVendoredName(timing.component) {
                    context.aneBook.record(component, ms: timing.milliseconds)
                }
            }
            context.aneStage1Ms = Date().timeIntervalSince(stage1Start) * 1000

            // Abort check at the stage boundary: a Generate tap
            // during the warm discards this attempt (its compile
            // cache persists — the next warm is faster) and the
            // GPU pipeline comes back instead.
            if box.swapAbortRequested() {
                ane.unloadResources()
                _ = await restoreGPU(reason: "aborted by a Generate tap", aneError: nil)
                return
            }
            guard box.isCurrentGeneration(swapGeneration) else {
                ane.unloadResources()
                _ = context.sampler.stop()
                if box.currentBridgeContext() === context {
                    box.setBridgeContext(nil)
                }
                recorder.logCell("ANE warm for \(pkg.id) superseded by a newer load — discarded, no record")
                return
            }
            box.store(pipeline: ane, taesd: box.currentTAESD(), kind: .ane)
            box.bridgeSend(.aneLoadSucceeded)
            box.rememberGpuReadyMs(context.gpuReadyMs)
            recorder.clearLoadMarker()
            recorder.logCell(String(format: "pipeline ANE stage 1 OK (swapped in): %.0f ms [%@] — ANE pipeline is now active; VAE loading in background", context.aneStage1Ms, context.aneBook.formatted()))

            // Stage 2 (VAE) in the background; its completion
            // writes the bridge's LOAD record (or the "ane-warm"
            // record for a re-warm), exactly as Build 6's stage 2
            // wrote the load record.
            if box.beginStage2(generation: swapGeneration) {
                Task.detached(priority: .utility) {
                    let stage2Start = Date()
                    var stage2Error: String? = nil
                    do {
                        try ane.loadStage2Resources { timing in
                            if let component = LoadComponent.fromVendoredName(timing.component) {
                                context.aneBook.record(component, ms: timing.milliseconds)
                            }
                        }
                    } catch {
                        stage2Error = error.localizedDescription
                    }
                    context.aneStage2Ms = Date().timeIntervalSince(stage2Start) * 1000
                    let totalMs = Date().timeIntervalSince(context.loadStart) * 1000
                    let peak = context.sampler.stop()
                    let footprintAfter = physFootprintBytes()
                    guard box.finishStage2(generation: swapGeneration,
                                           error: stage2Error) else {
                        recorder.logCell("ANE stage 2 settled for a superseded \(pkg.id) load — record skipped")
                        return
                    }
                    if let stage2Error {
                        recorder.logCell("pipeline ANE stage 2 FAILED: \(stage2Error) — ANE pipeline stays active; the VAE load is retried at first decode")
                    } else {
                        recorder.logCell(String(format: "pipeline ANE stage 2 OK (fully resident): %.0f ms, bridge total %.0f ms, peak footprint %d bytes across the whole bridge window", context.aneStage2Ms, totalMs, peak))
                    }
                    recorder.appendRecord(RunRecord(
                        candidateID: pkg.id, cellLabel: "LOAD-\(pkg.id)",
                        promptIndex: -1, prompt: "", seed: 0, steps: 0,
                        runKind: isRewarm ? "ane-warm" : "load",
                        ttfpMs: -1, stepTimesMs: [],
                        taesdDecodeTimesMs: [], previewsDecoded: 0,
                        finalDecodeMs: 0, totalMs: totalMs,
                        peakFootprintBytes: peak,
                        thermalSummary: "", producedImage: false,
                        failure: "GPU-first bridge: GPU ready in "
                            + String(format: "%.0f ms (%@ launch); ANE staged load stage 1 %.0f ms, stage 2 %.0f ms%@; footprint after %lld B",
                                             context.gpuReadyMs,
                                             context.cold ? "cold" : "warm",
                                             context.aneStage1Ms, context.aneStage2Ms,
                                             isRewarm ? " (peak sampled across the warm window only)" : "",
                                             footprintAfter)
                            + (stage2Error.map { "; ANE stage 2 FAILED: \($0)" } ?? ""),
                        loadStage1Ms: context.aneStage1Ms,
                        loadStage2Ms: context.aneStage2Ms,
                        loadComponentMs: context.aneBook.formatted(),
                        loadGpuReadyMs: context.gpuReadyMs,
                        loadCold: context.cold))
                    box.setBridgeContext(nil)
                }
            } else {
                // Superseded between the ANE store and the stage-2
                // begin (package switch): no record from this
                // context — but the sampler must not run forever.
                _ = context.sampler.stop()
                if box.currentBridgeContext() === context {
                    box.setBridgeContext(nil)
                }
            }
        } catch {
            // ANE load failed: degrade to GPU, never crash, never
            // loop. The machine moves warmingANE → recoveringGPU
            // → degradedGPU inside restoreGPU.
            box.bridgeSend(.aneLoadFailed)
            _ = await restoreGPU(reason: "failed", aneError: error.localizedDescription)
        }
    }

    /// Wait for / trigger a warm pipeline for `pkg` from a worker
    /// task. Whichever pipeline is active (GPU or ANE) serves the
    /// generation. During the ANE swap the tap ABORTS the swap and
    /// waits for the GPU pipeline to come back — it never fails
    /// because a swap was in flight. Returns false only on a real
    /// load failure (bridge phase .failed).
    nonisolated static func ensureWarm(pkg: DiscoveredPackage,
                                       box: PipelineBox,
                                       recorder: RunRecorder) async -> Bool {
        while true {
            if let snap = box.snapshot(), snap.packageID == pkg.id { return true }
            switch box.bridgePhase() {
            case .failed:
                return false
            case .warmingANE:
                box.requestSwapAbort()
                try? await Task.sleep(nanoseconds: 100_000_000)
            case .loadingGPU, .recoveringGPU:
                try? await Task.sleep(nanoseconds: 100_000_000)
            case .idle, .readyGPU, .readyANE, .degradedGPU:
                // No pipeline stored for this package and no load
                // in flight (nothing started, or the stored
                // pipeline belongs to another package): run the
                // bridge here.
                return await performBridgeLoad(pkg: pkg, box: box, recorder: recorder)
            }
        }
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
                self.warmStage = "\(pkg.id) warm (\(snap.kind.label)) — ready, generation starts instantly"
            }
            recorder.logCell("demo generating on the \(snap.kind.label) pipeline")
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
                // Build 7: a completed generation on the GPU
                // pipeline is the ANE warm's primary trigger.
                self.noteGenerationActivityCompleted()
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
            recorder.logCell("cell generating on the \(snap.kind.label) pipeline")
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
                // Build 7: cell completion is also a generation-
                // completed trigger for the ANE warm.
                self.noteGenerationActivityCompleted()
            }
        }
    }
}
