// SharpAI fork tests: Ergo SSD expert streaming on a synthetic checkpoint. Not part of upstream.
//
// The fixture checkpoint is written in the release layout (`layers.N.feed_forward.up_proj`,
// u8 MXFP4 plus `_scale`), then loaded resident and streamed. The streamed load must find
// every expert tensor in the shard (StackedExpertNaming), read experts from disk, and give
// the resident logits.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class SharpAIErgoStreamingTests: XCTestCase {

    private var directory: URL!

    /// Writes the fixture checkpoint; `overrides` change the tiny config. The fixture's ramp
    /// weights send every token to the same experts; `randomRouting` makes routing vary.
    private func writeCheckpoint(
        layers: Int = 5, overrides: [String: String] = [:], randomRouting: Bool = false
    ) throws {
        let json = SharpAIErgoTestFixture.tinyConfigJSON(layers: layers, overrides: overrides)
        let c = try SharpAIErgoTestFixture.configuration(json)
        var weights = SharpAIErgoTestFixture.checkpoint(for: c)
        // E8M0 scales 122...127 (2^-5...1): the fixture's bytes reach 2^128 and overflow.
        for (key, value) in weights where key.hasSuffix("_scale") {
            weights[key] = MLXArray((0 ..< value.size).map { UInt8(122 + $0 % 6) })
                .reshaped(value.shape)
        }
        if randomRouting {
            let embeddings = weights["tok_embeddings.weight"]!
            weights["tok_embeddings.weight"] = MLXRandom.normal(
                embeddings.shape, key: MLXRandom.key(100))
            for (n, key) in weights.keys.filter({ $0.hasSuffix("gate_kernel") }).sorted()
                .enumerated()
            {
                let shape = weights[key]!.shape
                weights[key] = (0.3 * MLXRandom.normal(shape, key: MLXRandom.key(UInt64(n))))
                    .asType(.bfloat16)
                let bias = key.replacingOccurrences(of: "gate_kernel", with: "router_bias")
                weights[bias] = MLXArray.zeros([shape[1]])
            }
        }
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ergo-stream-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        let shardOf = weights.keys.map { ($0, "model.safetensors") }
        let index = ["weight_map": Dictionary(uniqueKeysWithValues: shardOf)]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        try Data(json.utf8).write(to: directory.appendingPathComponent("config.json"))
    }

    override func tearDownWithError() throws {
        ExpertStreamingConfig.shared.deactivate()
        if let directory { try? FileManager.default.removeItem(at: directory) }
    }

    private func load(streaming: Bool) throws -> SharpAIErgoModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let creator = try XCTUnwrap(SharpAIErgoOverlay.creators["ergo"])
        let model = try XCTUnwrap(try creator(data) as? SharpAIErgoModel)
        if streaming {
            ExpertStreamingConfig.shared.activate(modelDirectory: directory, useDirectIO: true)
        }
        try loadWeights(modelDirectory: directory, model: model, lazyLoad: streaming)
        return model
    }

    /// Prompt logits, then decode steps through the cache.
    private func logits(_ model: SharpAIErgoModel, decode: [Int32] = [6, 7, 8]) throws -> [MLXArray]
    {
        let cache = try model.newCache(parameters: nil)
        var out = [model(MLXArray([Int32]([1, 2, 3, 4, 5])).reshaped(1, -1), cache: cache)[0, -1]]
        for token in decode {
            out.append(model(MLXArray([token]).reshaped(1, 1), cache: cache)[0, -1])
        }
        let result = out.map { $0.asType(.float32) }
        eval(result)
        return result
    }

    func testStreamedLoadFindsExpertsAndMatchesResident() throws {
        try writeCheckpoint()
        let resident = try logits(try load(streaming: false))
        let model = try load(streaming: true)

        var names: [String: String] = [:]
        for (path, module) in model.leafModules().flattened() {
            guard let switchLinear = module as? QuantizedSwitchLinear else { continue }
            XCTAssertEqual(switchLinear.mode, .mxfp4, path)
            names[path] = switchLinear.tensorName
        }
        let moeLayers = model.configuration.denseBlocks ..< model.configuration.hiddenLayers
        XCTAssertEqual(names.count, 3 * moeLayers.count)
        for layer in moeLayers {
            let p = "model.layers.\(layer).feed_forward.switch_mlp."
            let f = "layers.\(layer).feed_forward."
            XCTAssertEqual(names[p + "gate_proj"], f + "up_proj")
            XCTAssertEqual(names[p + "up_proj"], f + "up_proj")
            XCTAssertEqual(names[p + "down_proj"], f + "down_proj")
        }

        let before = StreamEngine.shared.snapshot()
        let streamed = try logits(model)
        let after = StreamEngine.shared.snapshot()
        let misses = after.misses - before.misses
        XCTAssertGreaterThan(misses, 0)
        // gateIsUp: a miss reads up and down only (the gate is the up slab).
        let c = model.configuration
        let upBytes = c.moeIntermediateSize * c.hiddenSize / 2
        let downBytes = c.hiddenSize * c.moeIntermediateSize / 2
        XCTAssertEqual(after.bytesRead - before.bytesRead, UInt64(misses * (upBytes + downBytes)))
        for (step, (s, r)) in zip(streamed, resident).enumerated() {
            let diff = abs(s - r).max().item(Float.self)
            let scale = abs(r).max().item(Float.self)
            XCTAssertTrue(scale.isFinite && scale > 0, "step \(step) scale \(scale)")
            XCTAssertLessThanOrEqual(diff, 0.01 * scale, "step \(step): \(diff) of \(scale)")
        }
    }

    /// More experts than slots, so next-layer guesses are not all resident: prefetch must
    /// read some, count them in the bytes read, and leave the logits unchanged.
    func testDecodePrefetchReadsGuessesAndMatchesResident() throws {
        try XCTSkipUnless(SwitchGLU.useStackedBuffers, "stacked streaming path disabled")
        try XCTSkipIf(SwitchGLU.lookaheadTopK == 0, "MLX_MOE_PREFETCH_TOPK=0 in the environment")
        let experts = 2 * SwitchGLU.MAX_CACHE_SLOTS
        try writeCheckpoint(
            layers: 6, overrides: ["num_experts": "\(experts)", "num_experts_per_tok": "4"],
            randomRouting: true)
        let decode = (6 ..< 22).map { Int32($0 % 32) }
        let resident = try logits(try load(streaming: false), decode: decode)
        let model = try load(streaming: true)
        model.model.linkLookahead(topK: 4, depth: 1, minLayer: 0)
        XCTAssertEqual(model.model.layers.map(\.lookaheadLinks.count), [0, 1, 1, 1, 1, 0])

        let before = StreamEngine.shared.snapshot()
        let streamed = try logits(model, decode: decode)
        SwitchGLU.prefetchQueue.sync {}
        let after = StreamEngine.shared.snapshot()
        let misses = after.misses - before.misses
        let prefetched = after.prefetchedUnits - before.prefetchedUnits
        XCTAssertGreaterThan(prefetched, 0)
        let c = model.configuration
        let expertBytes = 2 * c.moeIntermediateSize * c.hiddenSize / 2
        XCTAssertEqual(
            after.bytesRead - before.bytesRead, UInt64((misses + prefetched) * expertBytes))
        for (step, (s, r)) in zip(streamed, resident).enumerated() {
            let diff = abs(s - r).max().item(Float.self)
            let scale = abs(r).max().item(Float.self)
            XCTAssertLessThanOrEqual(diff, 0.01 * scale, "step \(step): \(diff) of \(scale)")
        }
    }
}
