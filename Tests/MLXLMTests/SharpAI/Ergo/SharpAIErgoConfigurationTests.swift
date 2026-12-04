// SharpAI fork overlay tests for the ergo configuration. Not part of upstream.

import Foundation
import XCTest

@testable import MLXLLM

final class SharpAIErgoConfigurationTests: XCTestCase {

    func testRealConfigDecodesAndValidates() throws {
        let c = try SharpAIErgoTestFixture.configuration(SharpAIErgoTestFixture.realConfigJSON)
        XCTAssertNoThrow(try c.validateForConstruction())
        XCTAssertEqual(c.hiddenLayers, 64)
        XCTAssertEqual(c.qkvWidth, 10240)
        XCTAssertEqual(c.slidingWindow, 512)
        XCTAssertNil(c.globalAttentionScale)
        XCTAssertEqual(c.denseIntermediateSize, 32768)
        XCTAssertEqual(c.sharedIntermediateSize, 8192)
        XCTAssertEqual(c.routedScalingFactor, 2.8284271247461903, accuracy: 1e-6)
        XCTAssertTrue(c.hasMXFP4Experts)
    }

    func testEveryFourthLayerIsGlobalAndOnlyLayerZeroIsDense() throws {
        let c = try SharpAIErgoTestFixture.configuration(SharpAIErgoTestFixture.realConfigJSON)
        let global = (0 ..< c.hiddenLayers).filter { c.attentionType(layer: $0) == .global }
        XCTAssertEqual(global, Array(stride(from: 3, to: 64, by: 4)))
        XCTAssertEqual((0 ..< c.hiddenLayers).filter { !c.isMoELayer($0) }, [0])
    }

    func testUnsupportedValuesAreRejected() throws {
        let cases: [(String, String)] = [
            ("model_type", #""llama""#),
            ("moe_latent_size", "64"),
            ("moe_routing_method", #""softmax_topk""#),
            ("moe_expert_output_rms_norm", "false"),
            ("quantization_config", #"{"quant_method": "fp8"}"#),
            ("num_experts_per_tok", "5"),
            ("num_key_value_heads", "3"),
        ]
        for (key, value) in cases {
            let json = SharpAIErgoTestFixture.tinyConfigJSON(overrides: [key: value])
            let c = try SharpAIErgoTestFixture.configuration(json)
            XCTAssertThrowsError(try c.validateForConstruction(), "\(key) = \(value)")
        }
    }

    func testMissingQuantizationConfigMeansUnquantizedExperts() throws {
        let json = SharpAIErgoTestFixture.tinyConfigJSON(overrides: ["quantization_config": "null"])
        let c = try SharpAIErgoTestFixture.configuration(json)
        XCTAssertNoThrow(try c.validateForConstruction())
        XCTAssertFalse(c.hasMXFP4Experts)
    }

    /// The loader asks the model for its tool-call format.
    func testModelDeclaresTheErgoToolCallFormat() throws {
        let c = try SharpAIErgoTestFixture.configuration(SharpAIErgoTestFixture.tinyConfigJSON())
        XCTAssertEqual(SharpAIErgoModel(c).toolCallFormat, .ergo)
    }
}
