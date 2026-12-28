// swift-tools-version:5.10
// The tester launcher for the native macOS host. It drives tools/macos/*.sh and the built
// baremetal binary; it does not reimplement them. Build: apps/macos-launcher/build-app.sh
import PackageDescription

let package = Package(
    name: "BareMetalLauncher",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "BareMetalLauncher",
            path: "Sources/BareMetalLauncher",
            resources: [.process("Resources")],
            swiftSettings: [.enableUpcomingFeature("BareSlashRegexLiterals")]
        ),
        .testTarget(name: "BareMetalLauncherTests", dependencies: ["BareMetalLauncher"])
    ]
)
