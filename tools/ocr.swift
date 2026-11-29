// Apple Vision text recognition. usage: swift ocr.swift image.png ... -> JSON {path: [lines]}
import Foundation
import Vision
import AppKit

var out: [String: [String]] = [:]
for path in CommandLine.arguments.dropFirst() {
    guard let image = NSImage(contentsOfFile: path),
          let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { out[path] = []; continue }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    request.recognitionLanguages = ["en-US", "zh-Hans"]
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([request])
    out[path] = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
}
let data = try! JSONSerialization.data(withJSONObject: out, options: [])
print(String(data: data, encoding: .utf8)!)
