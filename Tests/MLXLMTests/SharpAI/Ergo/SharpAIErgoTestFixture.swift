// SharpAI fork overlay test fixture for ergo. Not part of upstream.
//
// `realConfigJSON` is the Amazon Ergo MXFP4 config.json as published. `checkpoint(for:)` builds
// fake tensors with the names, dtypes and packing of the real shard headers, at any size.

import Foundation
import MLX

@testable import MLXLLM

enum SharpAIErgoTestFixture {

    static let realConfigJSON = """
        {
          "architectures": ["ErgoForCausalLM"],
          "bos_token_id": 2, "eos_token_id": 1,
          "first_dense_intermediate_size": 32768,
          "global_attention_every_n_layers": 4,
          "global_attention_scale": null,
          "head_dim": 128, "hidden_size": 8192, "intermediate_size": 4096,
          "local_attention_window": 512, "max_position_embeddings": 1048576,
          "model_flavor": "55b", "model_type": "ergo",
          "moe_expert_output_rms_norm": true, "moe_intermediate_size": 4096,
          "moe_latent_size": 0, "moe_load_balance_strategy": "deepseek",
          "moe_routed_scaling_factor": 2.8284271247461903,
          "moe_routing_method": "sigmoid_topk",
          "num_attention_heads": 64, "num_dense_blocks": 1, "num_experts": 256,
          "num_experts_per_tok": 8, "num_hidden_layers": 64, "num_key_value_heads": 8,
          "pad_token_id": 0, "quantization_config": {"quant_method": "mxfp4"},
          "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
          "shared_intermediate_size": 8192, "source_tp_size": 1,
          "tie_word_embeddings": false, "torch_dtype": "bfloat16", "vocab_size": 262144
        }
        """

    /// The real config scaled down: five layers, so layer 3 is global and layer 0 is dense.
    static func tinyConfigJSON(layers: Int = 5, overrides: [String: String] = [:]) -> String {
        var values: [String: String] = [
            "model_type": #""ergo""#, "hidden_size": "64", "num_hidden_layers": "\(layers)",
            "num_attention_heads": "4", "num_key_value_heads": "2", "head_dim": "16",
            "vocab_size": "32", "rms_norm_eps": "1e-12", "rope_theta": "1000000.0",
            "max_position_embeddings": "4096", "tie_word_embeddings": "false",
            "local_attention_window": "8", "global_attention_every_n_layers": "4",
            "global_attention_scale": "null", "num_dense_blocks": "1",
            "first_dense_intermediate_size": "128", "num_experts": "4",
            "num_experts_per_tok": "2", "moe_intermediate_size": "32",
            "shared_intermediate_size": "64", "moe_latent_size": "0",
            "moe_routed_scaling_factor": "2.8284271247461903",
            "moe_routing_method": #""sigmoid_topk""#, "moe_expert_output_rms_norm": "true",
            "quantization_config": #"{"quant_method": "mxfp4"}"#,
        ]
        values.merge(overrides) { _, new in new }
        return "{" + values.map { "\"\($0.key)\": \($0.value)" }.joined(separator: ", ") + "}"
    }

    static func configuration(_ json: String) throws -> SharpAIErgoConfiguration {
        try JSONDecoder.json5().decode(SharpAIErgoConfiguration.self, from: Data(json.utf8))
    }

    /// Fake checkpoint with every tensor the real shards hold for `config`, under the shard names.
    /// `extraLayers` adds layers past `num_hidden_layers`, as an untruncated checkpoint would have.
    static func checkpoint(for c: SharpAIErgoConfiguration, extraLayers: Int = 0)
        -> [String: MLXArray]
    {
        let h = c.hiddenSize
        let e = c.numExperts
        let m = c.moeIntermediateSize
        var w: [String: MLXArray] = [
            "tok_embeddings.weight": floats([c.vocabularySize, h]),
            "norm.weight": floats([h]),
            "output.weight": floats([c.vocabularySize, h], .bfloat16),
        ]
        for i in 0 ..< c.hiddenLayers + extraLayers {
            let p = "layers.\(i)."
            w[p + "attention.wqkv.weight"] = floats([c.qkvWidth, h], .bfloat16)
            w[p + "attention.wo.weight"] = floats([h, c.attentionHeads * c.headDim], .bfloat16)
            w[p + "attention.q_norm.weight"] = floats([c.headDim])
            w[p + "attention.k_norm.weight"] = floats([c.headDim])
            for norm in ["attention_norm", "ffn_norm", "post_attention_norm", "post_ffn_norm"] {
                w[p + norm + ".weight"] = floats([h])
            }
            w[p + "post_attention_residual.scale"] = floats([h])
            w[p + "post_ffn_residual.scale"] = floats([h])
            let f = p + "feed_forward."
            if i < c.denseBlocks {
                w[f + "up.weight"] = floats([c.denseIntermediateSize, h], .bfloat16)
                w[f + "down.weight"] = floats([h, c.denseIntermediateSize], .bfloat16)
                continue
            }
            w[f + "gate_kernel"] = floats([h, e], .bfloat16)
            w[f + "router_bias"] = floats([e])
            w[f + "up_proj"] = bytes([e, m, h / 2])
            w[f + "up_proj_scale"] = bytes([e, m, h / 32])
            w[f + "down_proj"] = bytes([e, h, m / 2])
            w[f + "down_proj_scale"] = bytes([e, h, m / 32])
            w[f + "expert_output_norm.scale"] = floats([e, h])
            w[f + "shared_up_proj"] = floats([c.sharedIntermediateSize, h], .bfloat16)
            w[f + "shared_down_proj"] = floats([h, c.sharedIntermediateSize], .bfloat16)
            w[f + "shared_expert_output_norm.scale"] = floats([h])
        }
        return w
    }

    /// Distinct, deterministic values so a wrong transpose or copy shows up.
    static func floats(_ shape: [Int], _ dtype: DType = .float32) -> MLXArray {
        let n = shape.reduce(1, *)
        return MLXArray((0 ..< n).map { Float($0) / Float(n) }).reshaped(shape).asType(dtype)
    }

    static func bytes(_ shape: [Int]) -> MLXArray {
        let n = shape.reduce(1, *)
        return MLXArray((0 ..< n).map { UInt8(truncatingIfNeeded: $0 &* 37 &+ 11) }).reshaped(shape)
    }
}
