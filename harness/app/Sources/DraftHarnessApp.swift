import SwiftUI
import UIKit

final class AppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        // Re-register the BGContinuedProcessingTask handlers in case
        // the system relaunches us for a task submitted by a previous
        // process (pre-warm load or a generation). Registration must
        // happen during launch.
        ContinuedProcessing.load.registerPersisted()
        ContinuedProcessing.generation.registerPersisted()
        return true
    }
}

@main
struct DraftHarnessApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
