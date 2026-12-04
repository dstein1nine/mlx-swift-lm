// SharpAI fork tests: Ergo against transformers golden logits. Not part of upstream.
//
// Needs a truncated real checkpoint with golden data, made by ~/dev/stream/scripts:
//   truncate-checkpoint.py <Ergo-mxfp4 dir> <out dir> 4
//   ergo-dequant-slice.py <out dir> <bf16 dir>        (transformers cannot load MXFP4)
//   ergo-golden.py <bf16 dir> <out dir> <text file>   (transformers 5.26, CPU)
// Set ERGO_GOLDEN_DIR to the out dir; the tests skip without it.
// Four layers: dense layer 0, MoE layers 1-3, and layer 3 is global (no RoPE). The long
// prompt (> 512 tokens) is the one where the sliding window drops keys. The streamed test
// reads the experts from the slice's shards (SSD streaming) and must meet the same bounds.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class SharpAIErgoGoldenTests: XCTestCase {

    private func goldenDirectory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["ERGO_GOLDEN_DIR"],
            FileManager.default.fileExists(atPath: path + "/golden.safetensors")
        else {
            throw XCTSkip("ERGO_GOLDEN_DIR is not set to a golden test model")
        }
        return URL(fileURLWithPath: path)
    }

    private func load(_ directory: URL, streaming: Bool) throws -> SharpAIErgoModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let creator = try XCTUnwrap(SharpAIErgoOverlay.creators["ergo"])
        let model = try XCTUnwrap(try creator(data) as? SharpAIErgoModel)
        if streaming {
            ExpertStreamingConfig.shared.activate(modelDirectory: directory, useDirectIO: true)
        }
        try loadWeights(modelDirectory: directory, model: model, lazyLoad: streaming)
        return model
    }

    /// Last-position logits after the prompt, then the reference's greedy tokens fed through
    /// the cache. For each step, how far the reference token is below our top logit: logits
    /// are bf16 (transformers' are fp32), so an exact bf16 tie can pick the other token.
    private func run(_ model: SharpAIErgoModel, ids: MLXArray, reference: [Int32]) throws
        -> (MLXArray, [Float], [Float])
    {
        let cache = try model.newCache(parameters: nil)
        let logits = model(ids.reshaped(1, -1), cache: cache)[0, -1].asType(.float32)
        var step = logits
        var gaps: [Float] = []
        var steps: [Float] = []
        for token in reference {
            let top = step.max().item(Float.self)
            gaps.append(top - step[Int(token)].item(Float.self))
            steps.append(bf16Step(top))
            step = model(MLXArray([token]).reshaped(1, 1), cache: cache)[0, -1].asType(.float32)
        }
        return (logits, gaps, steps)
    }

    /// Spacing of bf16 values (8 significant bits) at magnitude x.
    private func bf16Step(_ x: Float) -> Float {
        Float(sign: .plus, exponent: abs(x).exponent - 7, significand: 1)
    }

    private func check(
        _ model: SharpAIErgoModel, golden: [String: MLXArray], label: String
    ) throws {
        let switches = model.leafModules().flattened().compactMap { $0.1 as? QuantizedSwitchLinear }
        XCTAssertEqual(switches.count, 9)  // gate, up, down in 3 MoE layers
        XCTAssertTrue(switches.allSatisfy { $0.mode == .mxfp4 })
        for prompt in ["short", "long"] {
            let ids = try XCTUnwrap(golden["\(prompt).ids"])
            let expected = try XCTUnwrap(golden["\(prompt).logits"])
            let expectedGreedy = try XCTUnwrap(golden["\(prompt).greedy"]).asArray(Int32.self)
            let (logits, gaps, steps) = try run(model, ids: ids, reference: expectedGreedy)
            let maxDiff = abs(logits - expected).max().item(Float.self)
            let scale = abs(expected).max().item(Float.self)
            print(
                "[golden] ergo \(label) \(prompt): \(ids.size) tokens, max |dlogit| \(maxDiff) of \(scale), greedy gaps \(gaps)"
            )
            XCTAssertEqual(
                argMax(logits).item(Int32.self), argMax(expected).item(Int32.self),
                "\(label) \(prompt) argmax")
            XCTAssertLessThan(maxDiff, 0.01 * scale, "\(label) \(prompt) logits")
            for (i, (gap, step)) in zip(gaps, steps).enumerated() {
                XCTAssertLessThanOrEqual(gap, step, "\(label) \(prompt) greedy step \(i + 1)")
            }
        }
    }

    func testResidentMatchesTransformers() throws {
        let directory = try goldenDirectory()
        let golden = try loadArrays(url: directory.appendingPathComponent("golden.safetensors"))
        try check(try load(directory, streaming: false), golden: golden, label: "resident")
    }

    func testStreamedMatchesTransformers() throws {
        let directory = try goldenDirectory()
        let golden = try loadArrays(url: directory.appendingPathComponent("golden.safetensors"))
        defer { ExpertStreamingConfig.shared.deactivate() }
        let model = try load(directory, streaming: true)
        for (path, module) in model.leafModules().flattened() {
            guard let switchLinear = module as? QuantizedSwitchLinear else { continue }
            let name = try XCTUnwrap(switchLinear.tensorName, path)
            XCTAssertNotNil(ExpertStreamerManager.shared?.getFile(for: name), "\(path): \(name)")
        }
        let before = StreamEngine.shared.snapshot()
        try check(model, golden: golden, label: "streamed")
        XCTAssertGreaterThan(StreamEngine.shared.snapshot().bytesRead, before.bytesRead)
    }
}
