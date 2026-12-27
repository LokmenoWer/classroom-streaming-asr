// swift-tools-version: 5.9
import PackageDescription

// Run the same recording and protocol code on a Mac without an iOS simulator.
let package = Package(
    name: "ClassroomASR",
    platforms: [.macOS(.v13), .iOS(.v16)],
    targets: [
        .target(name: "ClassroomASR", path: "ClassroomASR/Core"),
        .testTarget(name: "ClassroomASRTests", dependencies: ["ClassroomASR"], path: "ClassroomASRTests")
    ]
)
