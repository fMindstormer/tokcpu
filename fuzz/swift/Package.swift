// swift-tools-version: 5.9
// swift-transformers for `python -m tokcpu check --runtimes js,swift` and `compat`: a command-line bridge on
// its Tokenizers module that answers the requests fuzz/compat.mjs answers (see Sources/compat/Bridge.swift).
// Build it once, from the repository's root (Swift 5.9 or later, macOS 13 or later):
//
//     swift build -c release --package-path fuzz/swift
//
// The version is pinned here and, with every package it pulls in, in Package.resolved; tokcpu/compat.py
// names the runtime after the version Package.resolved holds.
import PackageDescription

let package = Package(
    name: "tokcpu-swift",
    platforms: [.macOS(.v13)],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
    ],
    targets: [
        .executableTarget(
            name: "compat",
            dependencies: [
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
    ]
)
