import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

/// Disk-first run recording for Experiment 01.
///
/// Everything lands under Documents/exp01-results/:
///   runs.json   — every RunRecord, appended as runs complete
///   runs.csv    — regenerated from runs.json after every append
///                 (this is the file André scores from)
///   <cellLabel>/p<idx>-s<seed>/final.png       — final VAE image
///   <cellLabel>/p<idx>-s<seed>/preview-<k>.png — TAESD previews
///                 (seed-101 runs only, to bound disk use)
///   cell-log.txt — human-readable log incl. pipeline load times
///
/// Killed-run detection: before each run a marker (current-run.json)
/// is written naming the run about to start; completing the run
/// deletes it. On launch, a leftover marker means the previous run
/// never wrote its record — the app was killed mid-run (jetsam is
/// the expected cause on the 4 GB phone). A "killed" record is then
/// appended: an unrecorded stop is an interruption, never a user
/// cancel, and a jetsam cell is an automatic FAIL (EXPERIMENT-01 §4).
final class RunRecorder {
    let resultsURL: URL
    private let documentsURL: URL
    private let runsJSONURL: URL
    private let runsCSVURL: URL
    private let markerURL: URL
    private let loadMarkerURL: URL
    private let cellLogURL: URL
    private let lock = NSLock()

    /// Set during init when a leftover load-in-progress marker was
    /// recovered: the previous process died inside loadResources().
    /// HarnessEngine reads this and does NOT auto-retry the pre-warm
    /// (no crash loop) — it shows the failure + a manual Retry.
    /// Build 8: a leftover Build 7 marker (it carries a "phase" key
    /// the Build 8 LoadMarker no longer models) still decodes —
    /// synthesized Codable ignores the unknown key — and gets this
    /// same standard treatment.
    private(set) var recoveredLoadMarker: LoadMarker?

    /// Build 7 (kept by Build 8): true when this launch is a
    /// genuine first launch —
    /// the results store held nothing and no marker existed when
    /// the app started (fresh install). Evaluated in init BEFORE
    /// the recovery appends below write anything, so a delete +
    /// reinstall produces a provably cold LOAD record and an
    /// update launch never does. Feeds RunRecord.loadCold.
    let isColdLaunch: Bool

    init(documentsURL: URL) {
        self.documentsURL = documentsURL
        resultsURL = documentsURL.appendingPathComponent("exp01-results")
        runsJSONURL = resultsURL.appendingPathComponent("runs.json")
        runsCSVURL = resultsURL.appendingPathComponent("runs.csv")
        markerURL = resultsURL.appendingPathComponent("current-run.json")
        loadMarkerURL = resultsURL.appendingPathComponent("load-in-progress.json")
        cellLogURL = resultsURL.appendingPathComponent("cell-log.txt")
        try? FileManager.default.createDirectory(at: resultsURL, withIntermediateDirectories: true)
        let priorMarker = FileManager.default.fileExists(atPath: loadMarkerURL.path)
            || FileManager.default.fileExists(atPath: markerURL.path)
        isColdLaunch = ColdLaunch.isCold(
            priorResultsExist: ResultsExporter.hasResults(resultsURL: resultsURL),
            priorMarkerExisted: priorMarker)
        recoverKilledLoadIfNeeded()
        recoverKilledRunIfNeeded()
    }

    // MARK: - Load marker (Build 4: crash-during-load evidence)

    /// Write + flush the load-in-progress marker BEFORE
    /// loadResources() is called. Uses a synchronous atomic write so
    /// the marker is on disk even if the process is jetsammed
    /// seconds later.
    func markLoadStarted(_ marker: LoadMarker) {
        lock.lock(); defer { lock.unlock() }
        if let data = marker.encoded() {
            try? data.write(to: loadMarkerURL, options: .atomic)
            // Flush the containing directory entry as far as the
            // platform allows: the atomic write already fsyncs via
            // FileManager on Darwin in practice; log it too so the
            // cell log (separately appended) corroborates.
            logCellLocked("load marker written: candidate \(marker.candidateID), "
                + "footprint before \(marker.footprintBeforeBytes) bytes")
        }
    }

    func clearLoadMarker() {
        lock.lock(); defer { lock.unlock() }
        try? FileManager.default.removeItem(at: loadMarkerURL)
    }

    private func recoverKilledLoadIfNeeded() {
        guard let data = try? Data(contentsOf: loadMarkerURL),
              let marker = LoadMarker.decoded(from: data) else { return }
        recoveredLoadMarker = marker
        appendRecord(marker.killedLoadRecord())
        try? FileManager.default.removeItem(at: loadMarkerURL)
        logCell("recovered killed load: candidate \(marker.candidateID) "
            + "load started \(marker.startedAt) never finished — "
            + "pre-warm will NOT auto-retry (manual Retry only)")
    }

    // MARK: - Marker / killed-run recovery

    struct RunMarker: Codable {
        var candidateID: String
        var cellLabel: String
        var promptIndex: Int
        var prompt: String
        var seed: UInt32
        var steps: Int
        var startedAt: String
    }

    func markRunStarted(_ marker: RunMarker) {
        lock.lock(); defer { lock.unlock() }
        if let data = try? JSONEncoder().encode(marker) {
            try? data.write(to: markerURL, options: .atomic)
        }
    }

    func clearMarker() {
        lock.lock(); defer { lock.unlock() }
        try? FileManager.default.removeItem(at: markerURL)
    }

    private func recoverKilledRunIfNeeded() {
        guard let data = try? Data(contentsOf: markerURL),
              let marker = try? JSONDecoder().decode(RunMarker.self, from: data) else { return }
        let killed = RunRecord(
            candidateID: marker.candidateID, cellLabel: marker.cellLabel,
            promptIndex: marker.promptIndex, prompt: marker.prompt, seed: marker.seed,
            steps: marker.steps, runKind: "killed", ttfpMs: -1, stepTimesMs: [],
            taesdDecodeTimesMs: [], previewsDecoded: 0, finalDecodeMs: 0, totalMs: 0,
            peakFootprintBytes: -1, thermalSummary: "",
            producedImage: false,
            failure: "killed mid-run (no record written; jetsam suspected) — started \(marker.startedAt)")
        appendRecord(killed)
        try? FileManager.default.removeItem(at: markerURL)
        logCell("recovered killed run: \(marker.cellLabel) prompt \(marker.promptIndex) seed \(marker.seed)")
    }

    // MARK: - Records

    func loadRecords() -> [RunRecord] {
        guard let data = try? Data(contentsOf: runsJSONURL),
              let records = try? JSONDecoder().decode([RunRecord].self, from: data) else { return [] }
        return records
    }

    func appendRecord(_ record: RunRecord) {
        lock.lock(); defer { lock.unlock() }
        var records = loadRecords()
        records.append(record)
        if let data = try? JSONEncoder().encode(records) {
            try? data.write(to: runsJSONURL, options: .atomic)
        }
        var csv = RunRecord.csvHeader + "\n"
        csv += records.map { $0.csvRow() }.joined(separator: "\n") + "\n"
        try? csv.write(to: runsCSVURL, atomically: true, encoding: .utf8)
    }

    func logCell(_ line: String) {
        lock.lock(); defer { lock.unlock() }
        logCellLocked(line)
    }

    /// Append to cell-log.txt; caller must already hold `lock`.
    private func logCellLocked(_ line: String) {
        let stamped = "[\(ISO8601DateFormatter().string(from: Date()))] \(line)\n"
        if let data = stamped.data(using: .utf8) {
            if FileManager.default.fileExists(atPath: cellLogURL.path) {
                if let handle = try? FileHandle(forWritingTo: cellLogURL) {
                    _ = try? handle.seekToEnd()
                    try? handle.write(contentsOf: data)
                    try? handle.synchronize()
                    try? handle.close()
                }
            } else {
                try? data.write(to: cellLogURL)
            }
        }
    }

    // MARK: - Export (per-file shares, no zip — Build 7, kept by Build 8)

    /// One results file to share, in place: runs.csv or
    /// cell-log.txt at its stable path under the results folder.
    /// The share sheet reads the file at share time (runs.csv is
    /// rewritten atomically per append, so a share always picks up
    /// a complete file). Returns nil when the file is missing or
    /// empty — the UI says exactly that instead of presenting an
    /// empty share. Reads only what is on disk, so both shares work
    /// from a cold launch before any new run in this session.
    /// (Builds 1–6 zipped the whole folder here; André rejected
    /// the zip — the PNGs blew past the chat upload limit — so the
    /// zip path is gone entirely, not just hidden.)
    func resultsFile(_ file: ResultsFile) -> (url: URL, bytes: Int64)? {
        ResultsFiles.availableFile(resultsURL: resultsURL, file)
    }

    // MARK: - Images

    func runDir(cellLabel: String, promptIndex: Int, seed: UInt32) -> URL {
        let dir = resultsURL.appendingPathComponent(cellLabel)
            .appendingPathComponent("p\(promptIndex)-s\(seed)")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @discardableResult
    func savePNG(_ image: CGImage, to url: URL) -> Bool {
        guard let dest = CGImageDestinationCreateWithURL(
            url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return false }
        CGImageDestinationAddImage(dest, image, nil)
        return CGImageDestinationFinalize(dest)
    }
}
