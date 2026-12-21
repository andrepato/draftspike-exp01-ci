import Foundation
import BackgroundTasks

/// Facade for the iOS 26 `BGContinuedProcessingTask` — the system
/// progress popup (top of screen / Dynamic Island) André requires
/// for every long process in his apps (his "BCBackground" rule,
/// 2026-11-29). Adapted from CoreMLHarness's proven
/// ContinuedProcessing.swift, generalized to named instances so the
/// pipeline pre-warm (`.load`) and a demo generation (`.generation`)
/// each get their own task, title and persisted identifier.
///
/// The actual work (pipeline load / generation) runs in the engine's
/// own tasks; this facade owns only the visible progress contract:
/// registration, submission, progress updates, exactly-once
/// completion. Every method degrades gracefully: if registration or
/// submission fails, the work continues and the failure is logged —
/// the popup is required, but its absence must never block the work.
final class ContinuedProcessing {

    static let load = ContinuedProcessing(
        identifierPrefix: "com.andrepato.draftspike-harness.load",
        defaultsKey: "continuedLoadTaskIdentifier")
    static let generation = ContinuedProcessing(
        identifierPrefix: "com.andrepato.draftspike-harness.generate",
        defaultsKey: "continuedGenerationTaskIdentifier")

    /// Called when the system or the user cancels/expires the task.
    var onExpiration: (() -> Void)?

    /// Reports (work active, work finished) so a late-delivered task
    /// can be completed with the right result.
    var stateProvider: (() -> (active: Bool, finished: Bool))?

    private let identifierPrefix: String
    private let defaultsKey: String

    private let lock = NSLock()
    private var registered: Set<String> = []
    private var task: BGContinuedProcessingTask?
    private var identifier: String?
    private var title: String = ""
    private var completed = false
    private var logger: ((String) -> Void)?

    private init(identifierPrefix: String, defaultsKey: String) {
        self.identifierPrefix = identifierPrefix
        self.defaultsKey = defaultsKey
    }

    private func log(_ line: String) { logger?(line) }

    // MARK: - Registration

    /// Re-register the handler for a task submitted by a previous
    /// process. Called from the app delegate at launch.
    func registerPersisted() {
        guard let id = UserDefaults.standard.string(forKey: defaultsKey) else { return }
        _ = register(id)
    }

    private func register(_ id: String) -> Bool {
        lock.lock()
        if registered.contains(id) { lock.unlock(); return true }
        lock.unlock()
        // Registering the same identifier twice in one process is
        // fatal, hence the bookkeeping set above.
        let ok = BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: nil) { [weak self] bgTask in
            guard let self, let continued = bgTask as? BGContinuedProcessingTask else {
                bgTask.setTaskCompleted(success: false)
                return
            }
            self.handle(continued, identifier: id)
        }
        if ok {
            lock.lock()
            registered.insert(id)
            lock.unlock()
        }
        return ok
    }

    // MARK: - Submission

    /// - Parameter totalUnits: progress denominator (e.g. 100 for a
    ///   percent-style load, or the step count for a generation).
    func submit(title: String, subtitle: String, totalUnits: Int64,
                log: @escaping (String) -> Void) {
        logger = log
        let id = identifierPrefix + "." + UUID().uuidString
        lock.lock()
        identifier = id
        self.title = title
        completed = false
        task = nil
        lock.unlock()
        UserDefaults.standard.set(id, forKey: defaultsKey)
        guard register(id) else {
            log("BGContinuedProcessingTask: registration FAILED for \(id) — work continues, but without the system progress popup")
            return
        }
        let request = BGContinuedProcessingTaskRequest(
            identifier: id, title: title, subtitle: subtitle)
        request.strategy = .queue
        do {
            try BGTaskScheduler.shared.submit(request)
            log("BGContinuedProcessingTask submitted (\(id)) — system progress popup will show while the app is backgrounded")
        } catch {
            log("BGContinuedProcessingTask submit FAILED: \(error.localizedDescription) — work continues, but without the system progress popup")
        }
        lock.lock()
        task?.progress.totalUnitCount = totalUnits
        lock.unlock()
    }

    // MARK: - Task lifecycle

    private func handle(_ continued: BGContinuedProcessingTask, identifier id: String) {
        let persisted = UserDefaults.standard.string(forKey: defaultsKey)
        lock.lock()
        let mine = (id == identifier) || (id == persisted)
        if mine && identifier == nil { identifier = id }
        lock.unlock()

        guard mine else {
            continued.setTaskCompleted(success: false)
            return
        }
        // If the work already reached a terminal state before the
        // system delivered this task, complete it with the true result.
        if let state = stateProvider?(), !state.active {
            continued.setTaskCompleted(success: state.finished)
            lock.lock()
            if id == persisted { UserDefaults.standard.removeObject(forKey: defaultsKey) }
            completed = true
            lock.unlock()
            return
        }

        lock.lock()
        task = continued
        lock.unlock()

        continued.expirationHandler = { [weak self] in
            guard let self else { return }
            self.log("BGContinuedProcessingTask expired or was cancelled (system/user)")
            self.onExpiration?()
            self.finish(success: false)
        }
        log("BGContinuedProcessingTask is running (\(id))")
    }

    // MARK: - Progress & completion

    func update(completedUnits: Int64, totalUnits: Int64, subtitle: String) {
        lock.lock()
        let current = task
        let currentTitle = title
        lock.unlock()
        guard let current else { return }
        if totalUnits > 0 { current.progress.totalUnitCount = totalUnits }
        current.progress.completedUnitCount = completedUnits
        current.updateTitle(currentTitle, subtitle: subtitle)
    }

    /// Exactly-once completion; safe to call from any terminal path.
    func finish(success: Bool) {
        lock.lock()
        if completed { lock.unlock(); return }
        completed = true
        let current = task
        task = nil
        identifier = nil
        lock.unlock()
        UserDefaults.standard.removeObject(forKey: defaultsKey)
        current?.setTaskCompleted(success: success)
    }
}
