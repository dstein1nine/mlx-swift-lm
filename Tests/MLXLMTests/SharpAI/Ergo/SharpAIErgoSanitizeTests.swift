// SharpAI fork overlay tests for the ergo checkpoint mapping. Not part of upstream.
//
// The dry-load test stands in for loading a truncated real checkpoint: it runs the loader's
// steps (prepareCheckpoint, per-layer quantize, update with verify .all) on fake tensors that
// carry the real names, dtypes and MXFP4 packing.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class SharpAIErgoSanitizeTests: XCTestCase {

    private func tiny() throws -> SharpAIErgoConfiguration {
        let c = try SharpAIErgoTestFixture.configuration(SharpAIErgoTestFixture.tinyConfigJSON())
        try c.validateForConstruction()
        return c
    }

    func testTopLevelRenamesAndLayerPrefix() throws {
        let c = try tiny()
        let out = SharpAIErgoSanitizer.remapCheckpoint(
            SharpAIErgoTestFixture.checkpoint(for: c), configuration: c)
        for key in [
            "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight",
            "model.layers.0.attention.wqkv.weight", "model.layers.0.feed_forward.up.weight",
            "model.layers.1.post_ffn_residual.scale",
            "model.layers.1.feed_forward.router_bias",
            "model.layers.1.feed_forward.expert_output_norm.scale",
            "model.layers.1.feed_forward.shared_up_proj.weight",
            "model.layers.1.feed_forward.shared_expert_output_norm.scale",
        ] {
            XCTAssertNotNil(out[key], key)
        }
        XCTAssertFalse(out.keys.contains { !$0.hasPrefix("model.") && $0 != "lm_head.weight" })
    }

    func testGateKernelIsTransposedIntoALinearWeight() throws {
        let c = try tiny()
        let weights = SharpAIErgoTestFixture.checkpoint(for: c)
        let out = SharpAIErgoSanitizer.remapCheckpoint(weights, configuration: c)
        let gate = try XCTUnwrap(out["model.layers.1.feed_forward.gate_kernel.weight"])
        XCTAssertEqual(gate.shape, [c.numExperts, c.hiddenSize])
        let original = try XCTUnwrap(weights["layers.1.feed_forward.gate_kernel"])
        XCTAssertTrue(arrayEqual(gate, original.transposed()).item(Bool.self))
    }

    func testMXFP4ExpertsAreViewedAsWordsWithTheSameBytes() throws {
        let c = try tiny()
        let weights = SharpAIErgoTestFixture.checkpoint(for: c)
        let out = SharpAIErgoSanitizer.remapCheckpoint(weights, configuration: c)
        let f = "model.layers.1.feed_forward.switch_mlp."
        for (proj, inputs, outputs) in [
            ("up_proj", c.hiddenSize, c.moeIntermediateSize),
            ("down_proj", c.moeIntermediateSize, c.hiddenSize),
        ] {
            let weight = try XCTUnwrap(out[f + proj + ".weight"])
            let scales = try XCTUnwrap(out[f + proj + ".scales"])
            XCTAssertEqual(weight.dtype, .uint32)
            XCTAssertEqual(weight.shape, [c.numExperts, outputs, inputs / 8])
            XCTAssertEqual(scales.dtype, .uint8)
            XCTAssertEqual(scales.shape, [c.numExperts, outputs, inputs / 32])
            let original = try XCTUnwrap(weights["layers.1.feed_forward." + proj])
            let back = weight.view(dtype: .uint8)
            XCTAssertTrue(arrayEqual(back, original).item(Bool.self), proj)
        }
        XCTAssertNil(out["model.layers.1.feed_forward.up_proj"])
        XCTAssertNil(out["model.layers.1.feed_forward.up_proj_scale"])
    }

    /// The reference's lm_head matmul is float32, so the weight is stored that way.
    func testLMHeadIsFloat32() throws {
        let c = try tiny()
        let out = SharpAIErgoSanitizer.remapCheckpoint(
            SharpAIErgoTestFixture.checkpoint(for: c), configuration: c)
        XCTAssertEqual(try XCTUnwrap(out["lm_head.weight"]).dtype, .float32)
        let again = SharpAIErgoSanitizer.remapCheckpoint(out, configuration: c)
        XCTAssertEqual(try XCTUnwrap(again["lm_head.weight"]).dtype, .float32)
    }

    /// SwitchGLU's gate reads the up arrays: relu(u) * u = relu²(u).
    func testGateIsTheUpProjection() throws {
        let c = try tiny()
        let out = SharpAIErgoSanitizer.remapCheckpoint(
            SharpAIErgoTestFixture.checkpoint(for: c), configuration: c)
        let f = "model.layers.1.feed_forward.switch_mlp."
        for suffix in ["weight", "scales"] {
            let up = try XCTUnwrap(out[f + "up_proj." + suffix])
            let gate = try XCTUnwrap(out[f + "gate_proj." + suffix])
            XCTAssertTrue(arrayEqual(gate, up).item(Bool.self), suffix)
        }
    }

    func testLayersPastTheConfiguredCountAreDropped() throws {
        let c = try tiny()
        let out = SharpAIErgoSanitizer.remapCheckpoint(
            SharpAIErgoTestFixture.checkpoint(for: c, extraLayers: 2), configuration: c)
        XCTAssertFalse(out.keys.contains { $0.hasPrefix("model.layers.\(c.hiddenLayers).") })
        XCTAssertNotNil(out["model.layers.\(c.hiddenLayers - 1).attention.wo.weight"])
    }

    /// Every sanitized tensor lands on a module, and every module parameter is filled.
    func testDryLoadFillsEveryParameterExactly() throws {
        let c = try tiny()
        let model = SharpAIErgoModel(c)
        let prepared = try model.prepareCheckpoint(
            ModelCheckpoint(weights: SharpAIErgoTestFixture.checkpoint(for: c)))
        let weights = prepared.weights
        let perLayer = try XCTUnwrap(prepared.perLayerQuantization)
        XCTAssertNil(perLayer.quantization, "only the experts are quantized")

        quantize(model: model) { path, _ in
            guard weights["\(path).scales"] != nil,
                case .quantize(let q)? = perLayer.perLayerQuantization[path]
            else { return nil }
            return q.asTuple
        }
        let quantizedPaths = model.leafModules().flattened().compactMap { path, module in
            module is QuantizedSwitchLinear ? path : nil
        }
        XCTAssertEqual(quantizedPaths.count, 3 * (c.hiddenLayers - c.denseBlocks))

        let expected = Set(model.parameters().flattened().map(\.0))
        XCTAssertEqual(Set(weights.keys).subtracting(expected), [], "tensors with no module")
        XCTAssertEqual(expected.subtracting(weights.keys), [], "parameters with no tensor")
        XCTAssertNoThrow(
            try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all))
    }
}
