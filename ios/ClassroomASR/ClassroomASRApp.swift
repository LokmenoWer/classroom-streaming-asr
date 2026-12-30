import SwiftUI

@main
struct ClassroomASRApp: App {
    @StateObject private var model = RecordingModel()
    @Environment(\.scenePhase) private var phase

    init() {
        DevicePairing.installIfPresent()
    }

    var body: some Scene {
        WindowGroup {
            ContentView(model: model)
                .onChange(of: phase) { model.setVisible($0 != .background) }
        }
    }
}
