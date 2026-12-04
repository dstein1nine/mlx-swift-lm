// SharpAI fork overlay: ergo module tree. Not part of upstream mlx-swift-lm.
//
// M1 of stream/ERGO.md: every checkpoint tensor has a home under the name SharpAIErgoSanitizer
// gives it. The forward pass, the cache and LLMModel conformance come with M2 (golden test).
// Experts have no gate projection, so they use two SwitchLinear layers with SwitchGLU's names;
// M3 swaps in a gate-less SwitchGLU for SSD streaming without changing any key.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// RMSNorm weight (`attention_norm`, `q_norm`, `model.norm`, ...).
final class SharpAIErgoRMSNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float) {
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        self.eps = eps
        super.init()
    }
}

/// A module holding one `scale` tensor: residual gates and the per-expert output norms.
final class SharpAIErgoScale: Module {
    @ParameterInfo(key: "scale") var scale: MLXArray

    init(_ shape: [Int]) {
        self._scale.wrappedValue = MLXArray.zeros(shape)
        super.init()
    }
}

final class SharpAIErgoAttention: Module {
    @ModuleInfo(key: "wqkv") var wqkv: Linear
    @ModuleInfo(key: "wo") var wo: Linear
    @ModuleInfo(key: "q_norm") var qNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: SharpAIErgoRMSNorm
    let attentionType: SharpAIErgoConfiguration.AttentionType

    init(_ config: SharpAIErgoConfiguration, layer: Int) {
        attentionType = config.attentionType(layer: layer)
        _wqkv.wrappedValue = Linear(config.hiddenSize, config.qkvWidth, bias: false)
        _wo.wrappedValue = Linear(
            config.attentionHeads * config.headDim, config.hiddenSize, bias: false)
        _qNorm.wrappedValue = SharpAIErgoRMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        _kNorm.wrappedValue = SharpAIErgoRMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        super.init()
    }
}

/// Dense MLP of the leading layers: `up`, then `down`, no gate.
final class SharpAIErgoDenseMLP: Module {
    @ModuleInfo(key: "up") var up: Linear
    @ModuleInfo(key: "down") var down: Linear

    init(_ config: SharpAIErgoConfiguration) {
        _up.wrappedValue = Linear(config.hiddenSize, config.denseIntermediateSize, bias: false)
        _down.wrappedValue = Linear(config.denseIntermediateSize, config.hiddenSize, bias: false)
        super.init()
    }
}

/// Stacked routed experts without a gate projection.
final class SharpAIErgoSwitchMLP: Module {
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    init(_ config: SharpAIErgoConfiguration) {
        _upProj.wrappedValue = SwitchLinear(
            inputDims: config.hiddenSize, outputDims: config.moeIntermediateSize,
            numExperts: config.numExperts, bias: false)
        _downProj.wrappedValue = SwitchLinear(
            inputDims: config.moeIntermediateSize, outputDims: config.hiddenSize,
            numExperts: config.numExperts, bias: false)
        super.init()
    }
}

final class SharpAIErgoMoE: Module {
    @ModuleInfo(key: "gate_kernel") var gateKernel: Linear
    @ParameterInfo(key: "router_bias") var routerBias: MLXArray
    @ModuleInfo(key: "switch_mlp") var switchMLP: SharpAIErgoSwitchMLP
    @ModuleInfo(key: "expert_output_norm") var expertOutputNorm: SharpAIErgoScale
    @ModuleInfo(key: "shared_up_proj") var sharedUpProj: Linear
    @ModuleInfo(key: "shared_down_proj") var sharedDownProj: Linear
    @ModuleInfo(key: "shared_expert_output_norm") var sharedExpertOutputNorm: SharpAIErgoScale

    init(_ config: SharpAIErgoConfiguration) {
        _gateKernel.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
        _routerBias.wrappedValue = MLXArray.zeros([config.numExperts])
        _switchMLP.wrappedValue = SharpAIErgoSwitchMLP(config)
        _expertOutputNorm.wrappedValue = SharpAIErgoScale([config.numExperts, config.hiddenSize])
        _sharedUpProj.wrappedValue = Linear(
            config.hiddenSize, config.sharedIntermediateSize, bias: false)
        _sharedDownProj.wrappedValue = Linear(
            config.sharedIntermediateSize, config.hiddenSize, bias: false)
        _sharedExpertOutputNorm.wrappedValue = SharpAIErgoScale([config.hiddenSize])
        super.init()
    }
}

final class SharpAIErgoDecoderLayer: Module {
    @ModuleInfo(key: "attention") var attention: SharpAIErgoAttention
    /// `SharpAIErgoDenseMLP` for the leading dense layers, `SharpAIErgoMoE` after them.
    @ModuleInfo(key: "feed_forward") var feedForward: Module
    @ModuleInfo(key: "attention_norm") var attentionNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "post_attention_norm") var postAttentionNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "post_ffn_norm") var postFFNNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "post_attention_residual") var postAttentionResidual: SharpAIErgoScale
    @ModuleInfo(key: "post_ffn_residual") var postFFNResidual: SharpAIErgoScale

    init(_ config: SharpAIErgoConfiguration, layer: Int) {
        let norm = { SharpAIErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps) }
        _attention.wrappedValue = SharpAIErgoAttention(config, layer: layer)
        _feedForward.wrappedValue =
            config.isMoELayer(layer) ? SharpAIErgoMoE(config) : SharpAIErgoDenseMLP(config)
        _attentionNorm.wrappedValue = norm()
        _ffnNorm.wrappedValue = norm()
        _postAttentionNorm.wrappedValue = norm()
        _postFFNNorm.wrappedValue = norm()
        _postAttentionResidual.wrappedValue = SharpAIErgoScale([config.hiddenSize])
        _postFFNResidual.wrappedValue = SharpAIErgoScale([config.hiddenSize])
        super.init()
    }
}

final class SharpAIErgoInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [SharpAIErgoDecoderLayer]
    let norm: SharpAIErgoRMSNorm

    init(_ config: SharpAIErgoConfiguration) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        layers = (0 ..< config.hiddenLayers).map { SharpAIErgoDecoderLayer(config, layer: $0) }
        norm = SharpAIErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }
}

final class SharpAIErgoModel: Module {
    let configuration: SharpAIErgoConfiguration
    let model: SharpAIErgoInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ configuration: SharpAIErgoConfiguration) {
        self.configuration = configuration
        self.model = SharpAIErgoInner(configuration)
        if !configuration.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(
                configuration.hiddenSize, configuration.vocabularySize, bias: false)
        }
        super.init()
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        SharpAIErgoSanitizer.remapCheckpoint(weights, configuration: configuration)
    }

    /// Sanitizes, then gives the MXFP4 expert layers their per-layer quantization entries.
    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = sanitize(weights: checkpoint.weights)
        guard configuration.hasMXFP4Experts else { return checkpoint }
        return SharpAIOverlay.applyMXFP4ExpertQuantization(checkpoint)
    }
}
