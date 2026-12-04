// SharpAI fork overlay: ergo configuration. Not part of upstream mlx-swift-lm.
//
// Keys follow the config.json of the Amazon Ergo MXFP4 checkpoint (read from disk 2026-12-03).
// The layer schedule (global attention on every n-th layer, counting from 1) comes from
// transformers' modeling_ergo.py as summarised in stream/ERGO.md; the golden test confirms it.

import Foundation
import MLXLMCommon

public enum SharpAIErgoError: LocalizedError, Equatable {
    case invalidConfiguration(String)
    case unsupported(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let detail): return "Ergo invalid configuration: \(detail)"
        case .unsupported(let detail): return "Ergo unsupported: \(detail)"
        }
    }
}

/// Top-level `config.json` for `model_type: ergo`.
public struct SharpAIErgoConfiguration: Decodable, Sendable {
    public static let expectedModelType = "ergo"

    public enum AttentionType: String, Sendable { case sliding, global }

    public let modelType: String
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let vocabularySize: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let maxPositionEmbeddings: Int
    public let tieWordEmbeddings: Bool
    /// Sliding-window length of the local attention layers (`local_attention_window`).
    public let slidingWindow: Int
    /// Every n-th layer, counting from 1, uses global attention without RoPE.
    public let globalAttentionEveryNLayers: Int
    /// Optional attention scale for the global layers; nil means 1/sqrt(head_dim).
    public let globalAttentionScale: Float?
    /// Leading dense MLP layers (`num_dense_blocks`).
    public let denseBlocks: Int
    /// Width of the dense MLP layers (`first_dense_intermediate_size`).
    public let denseIntermediateSize: Int
    public let numExperts: Int
    public let numExpertsPerTok: Int
    public let moeIntermediateSize: Int
    public let sharedIntermediateSize: Int
    public let moeLatentSize: Int
    public let routedScalingFactor: Float
    public let routingMethod: String
    public let expertOutputRMSNorm: Bool
    /// `quantization_config.quant_method`, nil when the checkpoint is not quantized.
    public let quantMethod: String?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case slidingWindow = "local_attention_window"
        case globalAttentionEveryNLayers = "global_attention_every_n_layers"
        case globalAttentionScale = "global_attention_scale"
        case denseBlocks = "num_dense_blocks"
        case denseIntermediateSize = "first_dense_intermediate_size"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedIntermediateSize = "shared_intermediate_size"
        case moeLatentSize = "moe_latent_size"
        case routedScalingFactor = "moe_routed_scaling_factor"
        case routingMethod = "moe_routing_method"
        case expertOutputRMSNorm = "moe_expert_output_rms_norm"
        case quantizationConfig = "quantization_config"
    }

    private struct QuantizationConfig: Decodable {
        let quantMethod: String?
        enum CodingKeys: String, CodingKey { case quantMethod = "quant_method" }
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decode(String.self, forKey: .modelType)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        ropeTheta = try c.decode(Float.self, forKey: .ropeTheta)
        maxPositionEmbeddings = try c.decode(Int.self, forKey: .maxPositionEmbeddings)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        slidingWindow = try c.decode(Int.self, forKey: .slidingWindow)
        globalAttentionEveryNLayers = try c.decode(Int.self, forKey: .globalAttentionEveryNLayers)
        globalAttentionScale = try c.decodeIfPresent(Float.self, forKey: .globalAttentionScale)
        denseBlocks = try c.decode(Int.self, forKey: .denseBlocks)
        denseIntermediateSize = try c.decode(Int.self, forKey: .denseIntermediateSize)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        sharedIntermediateSize = try c.decode(Int.self, forKey: .sharedIntermediateSize)
        moeLatentSize = try c.decodeIfPresent(Int.self, forKey: .moeLatentSize) ?? 0
        routedScalingFactor = try c.decode(Float.self, forKey: .routedScalingFactor)
        routingMethod = try c.decode(String.self, forKey: .routingMethod)
        expertOutputRMSNorm =
            try c.decodeIfPresent(Bool.self, forKey: .expertOutputRMSNorm) ?? false
        quantMethod = try c.decodeIfPresent(QuantizationConfig.self, forKey: .quantizationConfig)?
            .quantMethod
    }

    /// Fused `wqkv` output width: queries, then keys, then values.
    public var qkvWidth: Int { (attentionHeads + 2 * kvHeads) * headDim }

    public func attentionType(layer: Int) -> AttentionType {
        (layer + 1) % globalAttentionEveryNLayers == 0 ? .global : .sliding
    }

    public func isMoELayer(_ layer: Int) -> Bool { layer >= denseBlocks }

    /// Routed experts are MXFP4: the checkpoint stores packed bytes plus E8M0 scales.
    public var hasMXFP4Experts: Bool { quantMethod == "mxfp4" }

    public func validateForConstruction() throws {
        func invalid(_ detail: String) -> SharpAIErgoError { .invalidConfiguration(detail) }
        guard modelType == Self.expectedModelType else {
            throw invalid("model_type must be ergo, got \(modelType)")
        }
        guard hiddenLayers > 0, hiddenSize > 0, headDim > 0, attentionHeads > 0, kvHeads > 0,
            attentionHeads % kvHeads == 0
        else {
            throw invalid("counts must be positive and heads divisible by kv heads")
        }
        guard globalAttentionEveryNLayers > 0, slidingWindow > 0 else {
            throw invalid(
                "global_attention_every_n_layers and local_attention_window must be positive")
        }
        guard (0 ... hiddenLayers).contains(denseBlocks), denseIntermediateSize > 0 else {
            throw invalid("num_dense_blocks must be in 0...num_hidden_layers")
        }
        guard numExperts > 0, (1 ... numExperts).contains(numExpertsPerTok),
            moeIntermediateSize > 0, sharedIntermediateSize > 0
        else {
            throw invalid("MoE layers need experts, top-k <= experts and positive widths")
        }
        guard moeLatentSize == 0 else {
            throw SharpAIErgoError.unsupported("moe_latent_size \(moeLatentSize) (only 0)")
        }
        guard routingMethod == "sigmoid_topk" else {
            throw SharpAIErgoError.unsupported("moe_routing_method \(routingMethod)")
        }
        guard expertOutputRMSNorm else {
            throw SharpAIErgoError.unsupported("moe_expert_output_rms_norm false")
        }
        if let quantMethod, quantMethod != "mxfp4" {
            throw SharpAIErgoError.unsupported("quant_method \(quantMethod) (only mxfp4)")
        }
        if hasMXFP4Experts, hiddenSize % 32 != 0 || moeIntermediateSize % 32 != 0 {
            throw invalid("MXFP4 experts need hidden and moe widths divisible by 32")
        }
    }
}
