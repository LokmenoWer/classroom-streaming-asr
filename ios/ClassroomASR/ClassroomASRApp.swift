import SwiftUI

@main
struct ClassroomASRApp: App {
    @StateObject private var controller = TranscriptionController()

    var body: some Scene {
        WindowGroup {
            ContentView(controller: controller)
        }
    }
}
