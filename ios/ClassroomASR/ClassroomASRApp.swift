import SwiftUI

@main
struct ClassroomASRApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var controller = TranscriptionController()

    var body: some Scene {
        WindowGroup {
            ContentView(controller: controller)
                .onChange(of: scenePhase) { phase in
                    if phase == .active { controller.checkSession() }
                }
        }
    }
}
