import Foundation
import CoreML
import StableDiffusion
import UIKit

/// Experiment 01 harness engine.
///
/// Packages live in Documents/packages/<CandidateID>/ — a folder of
/// compiled .mlmodelc components + vocab.json + merges.txt (+ the
/// TAESDDecoder<px>.mlmodelc if the conversion included it). They
/// arrive bundled inside the app (first-launch install from
/// BundledPackages/, see BundledPackageInstaller) or via the Files
/// app / import picker. A cell run loads the
/// pipeline ONCE, then runs the fixed 12 prompts × 3 seeds at the
/// cell's step count, decoding a TAESD preview from the denoised
/// latent after every step (throttled by PreviewCadence) inside the
/// pipeline's progress handler.
///
/// Per run it records (EXPERIMENT-01 §4): TTFP (generate start →
/// first TAESD preview decoded), per-step times from the progress
/// callbacks, TAESD decode times, final VAE decode time (last
/// callback → generateImages return), total, peak phys_footprint,
/// thermal samples. Records are written by RunRecorder the moment a
/// run finishes — a jetsam kill therefore leaves the marker behind
/// and is recovered as a "killed" record on next launch.
@MainActor
final class HarnessEngine: ObservableObject {

    struct DiscoveredPackage: Identifiable, Equatable {
        var id: String { spec.id }
        let spec: CandidateSpec
        let url: URL
        let totalBytes: Int64
        let hasTAESD: Bool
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

    let recorder: RunRecorder
    private var packagesRoot: URL
    private var cancelRequested = false

    var selectedSpec: CandidateSpec? { CandidateSpec.named(selectedPackageID) }
    var selectedPackage: DiscoveredPackage? { packages.first { $0.id == selectedPackageID } }

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        packagesRoot = docs.appendingPathComponent("packages")
        recorder = RunRecorder(documentsURL: docs)
        try? FileManager.default.createDirectory(at: packagesRoot, withIntermediateDirectories: true)
        // First launch: install any packages bundled inside the app
        // (BundledPackages/<ID>, injected at signing time) into
        // Documents/packages — after this, discovery sees them like
        // any imported package. One-time copy (~1 GB per candidate);
        // later launches find the folders present and skip it.
        if let bundledRoot = Bundle.main.resourceURL?
            .appendingPathComponent("BundledPackages") {
            BundledPackageInstaller.installBundledPackages(
                bundledRoot: bundledRoot, packagesRoot: packagesRoot)
        }
        completedRuns = recorder.loadRecords().count
        refreshPackages()
    }

    // MARK: - Package discovery / import

    func refreshPackages() {
        let fm = FileManager.default
        var found: [DiscoveredPackage] = []
        let dirs = (try? fm.contentsOfDirectory(at: packagesRoot,
                                                includingPropertiesForKeys: nil)) ?? []
        for dir in dirs {
            guard let spec = CandidateSpec.named(dir.lastPathComponent) else { continue }
            let required = ["Unet.mlmodelc", "TextEncoder.mlmodelc",
                            "VAEDecoder.mlmodelc", "vocab.json", "merges.txt"]
            guard required.allSatisfy({ fm.fileExists(atPath: dir.appendingPathComponent($0).path) })
            else { continue }
            var bytes: Int64 = 0
            if let en = fm.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey]) {
                for case let f as URL in en {
                    bytes += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
                }
            }
            let taesd = fm.fileExists(
                atPath: dir.appendingPathComponent("\(spec.taesdModelName).mlmodelc").path)
            found.append(DiscoveredPackage(spec: spec, url: dir, totalBytes: bytes, hasTAESD: taesd))
        }
        packages = found.sorted { $0.id < $1.id }
        if let first = packages.first, selectedPackage == nil {
            selectedPackageID = first.id
            selectedSteps = first.spec.stepOptions.last ?? 4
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
    /// this session. Every outcome is surfaced by the UI — no silent
    /// failure, and no empty zip when nothing is recorded yet.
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

    // MARK: - Cell run

    func cancelCell() { cancelRequested = true }

    func runCell() {
        guard !isRunning, let pkg = selectedPackage, let spec = selectedSpec else { return }
        let cell = CellSpec(candidateID: spec.id, steps: selectedSteps)
        isRunning = true
        cancelRequested = false
        lastFinal = nil
        statusLine = "Loading pipeline for \(cell.label)…"
        recorder.logCell("cell start: \(cell.label) package \(spec.modelLabel), \(pkg.totalBytes) bytes on disk, TAESD: \(pkg.hasTAESD)")

        let recorder = self.recorder
        let packageURL = pkg.url
        let steps = selectedSteps

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            let mlConfig = MLModelConfiguration()
            mlConfig.computeUnits = .cpuAndNeuralEngine
            do {
                let loadStart = Date()
                let pipeline = try StableDiffusionPipeline(
                    resourcesAt: packageURL, controlNet: [],
                    configuration: mlConfig, disableSafety: true,
                    reduceMemory: true)
                try pipeline.loadResources()
                let loadMs = Date().timeIntervalSince(loadStart) * 1000
                recorder.logCell(String(format: "pipeline load: %.0f ms (first cell run includes ANE compile)", loadMs))
                await MainActor.run { self.statusLine = "Running \(cell.label)…" }

                let taesd = pkg.hasTAESD
                    ? TAESDPreviewDecoder(packageURL: packageURL, modelName: spec.taesdModelName)
                    : nil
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
                pipeline.unloadResources()
                recorder.logCell("cell done: \(cell.label)")
                await MainActor.run {
                    self.isRunning = false
                    self.statusLine = "Cell \(cell.label) finished."
                    self.progressText = ""
                }
            } catch {
                recorder.logCell("cell \(cell.label) FAILED at pipeline load: \(error.localizedDescription)")
                await MainActor.run {
                    self.isRunning = false
                    self.statusLine = "Pipeline load failed: \(error.localizedDescription)"
                }
            }
        }
    }
}
