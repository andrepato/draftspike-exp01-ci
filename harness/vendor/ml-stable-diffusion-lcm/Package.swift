// swift-tools-version: 5.8
// Vendored copy of apple/ml-stable-diffusion (see VENDORED.md):
// trimmed to the StableDiffusion library target only (CLI + tests
// removed); the LCM scheduler patch is applied under swift/.

import PackageDescription

let package = Package(
    name: "stable-diffusion",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
    ],
    products: [
        .library(
            name: "StableDiffusion",
            targets: ["StableDiffusion"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers.git", exact: "0.1.8"),
    ],
    targets: [
        .target(
            name: "StableDiffusion",
            dependencies: [
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            path: "swift/StableDiffusion"),
    ]
)
