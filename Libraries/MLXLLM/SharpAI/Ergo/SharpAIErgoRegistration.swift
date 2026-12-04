// SharpAI fork overlay: ergo creator. Not part of upstream mlx-swift-lm.
//
// Same closure shape as LLMTypeRegistry: decode, validate, construct. Checked against
// transformers logits on a truncated, dequantized Ergo checkpoint (SharpAIErgoGoldenTests).

import Foundation
import MLXLMCommon

public enum SharpAIErgoOverlay {

    /// Creators keyed by `model_type`.
    nonisolated(unsafe) public static let creators: [String: (Data) throws -> any LanguageModel] = [
        "ergo": { data in
            let configuration = try JSONDecoder.json5().decode(
                SharpAIErgoConfiguration.self, from: data)
            try configuration.validateForConstruction()
            return SharpAIErgoModel(configuration)
        }
    ]
}
