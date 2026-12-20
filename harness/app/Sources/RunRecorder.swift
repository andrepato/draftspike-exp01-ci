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
    private let cellLogURL: URL
    private let lock = NSLock()

    init(documentsURL: URL) {
        self.documentsURL = documentsURL
        resultsURL = documentsURL.appendingPathComponent("exp01-results")
        runsJSONURL = resultsURL.appendingPathComponent("runs.json")
        runsCSVURL = resultsURL.appendingPathComponent("runs.csv")
        markerURL = resultsURL.appendingPathComponent("current-run.json")
        cellLogURL = resultsURL.appendingPathComponent("cell-log.txt")
        try? FileManager.default.createDirectory(at: resultsURL, withIntermediateDirectories: true)
        recoverKilledRunIfNeeded()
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
        let stamped = "[\(ISO8601DateFormatter().string(from: Date()))] \(line)\n"
        if let data = stamped.data(using: .utf8) {
            if FileManager.default.fileExists(atPath: cellLogURL.path) {
                if let handle = try? FileHandle(forWritingTo: cellLogURL) {
                    _ = try? handle.seekToEnd()
                    try? handle.write(contentsOf: data)
                    try? handle.close()
                }
            } else {
                try? data.write(to: cellLogURL)
            }
        }
    }

    // MARK: - Export

    /// One-tap export: zip the ENTIRE results folder into Documents/
    /// as draftspike-results-<date>.zip (next to exp01-results/, so a
    /// later export never zips a previous archive) and return its URL
    /// + size for the share sheet. Reads only what is on disk, so it
    /// works from a cold launch before any new run. Throws
    /// ResultsExportError.noResults when nothing has been recorded
    /// yet — the UI reports that instead of sharing an empty zip.
    func exportResultsZip(now: Date = Date()) throws -> (url: URL, bytes: Int64) {
        let dest = documentsURL.appendingPathComponent(
            ResultsExporter.archiveName(for: now))
        let bytes = try ResultsExporter.makeArchive(
            resultsURL: resultsURL, destinationURL: dest, now: now)
        return (dest, bytes)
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
