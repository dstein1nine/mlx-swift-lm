// SharpAI fork overlay: ergo model. Not part of upstream mlx-swift-lm.
//
// Follows transformers' modeling_ergo.py (5.26). Module keys keep the checkpoint's own names
// (SharpAIErgoSanitizer). Precision as in the reference: the residual stream, every RMSNorm,
// the residual gates and the router run in float32; the attention and MLP branches run in the
// checkpoint dtype (bf16). Experts have no gate projection: SwitchGLU with activation relu
// and the gate reading the up weights computes relu(u) * u = relu²(u), and keeps SwitchGLU's
// SSD streaming paths (SharpAIErgoSanitizer makes the gate alias). `gateIsUp` makes those paths
// read and multiply up once.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// RMSNorm computed in float32 (weight included), returned in the input dtype.
final class SharpAIErgoRMSNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float) {
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        self.eps = eps
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: weight.asType(.float32), eps: eps)
            .asType(x.dtype)
    }
}

/// A module holding one `scale` tensor: residual gates and the expert output norms.
final class SharpAIErgoScale: Module {
    @ParameterInfo(key: "scale") var scale: MLXArray

    init(_ shape: [Int]) {
        self._scale.wrappedValue = MLXArray.zeros(shape)
        super.init()
    }

    /// Residual gate: `sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) * residual`.
    func gate(_ branch: MLXArray, residual: MLXArray) -> MLXArray {
        let w = scale.asType(.float32)
        let g = sigmoid(w)
        let r = sqrt(1 + g) * exp(-0.5 * softplus(w))
        return g * branch + r * residual
    }
}

/// Plain RMS normalisation over the last axis in float32, without a weight.
private func ergoRMS(_ x: MLXArray, eps: Float) -> MLXArray {
    let x = x.asType(.float32)
    return x * rsqrt(mean(x * x, axis: -1, keepDims: true) + eps)
}

private func relu2(_ x: MLXArray) -> MLXArray {
    let r = relu(x)
    return r * r
}

final class SharpAIErgoAttention: Module {
    @ModuleInfo(key: "wqkv") var wqkv: Linear
    @ModuleInfo(key: "wo") var wo: Linear
    @ModuleInfo(key: "q_norm") var qNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: SharpAIErgoRMSNorm
    let attentionType: SharpAIErgoConfiguration.AttentionType
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    /// `sqrt(global_attention_scale)` on q and k of global layers, when the config sets it.
    let qkScale: Float?
    /// Interleaved-pair RoPE on sliding layers only; global layers have no position encoding.
    let rope: RoPE?

    init(_ config: SharpAIErgoConfiguration, layer: Int) {
        attentionType = config.attentionType(layer: layer)
        heads = config.attentionHeads
        kvHeads = config.kvHeads
        headDim = config.headDim
        scale = 1 / Float(config.headDim).squareRoot()
        let global = attentionType == .global
        qkScale = global ? config.globalAttentionScale.map { $0.squareRoot() } : nil
        rope =
            global
            ? nil
            : RoPE(dimensions: config.headDim, traditional: true, base: config.ropeTheta)
        _wqkv.wrappedValue = Linear(config.hiddenSize, config.qkvWidth, bias: false)
        _wo.wrappedValue = Linear(heads * headDim, config.hiddenSize, bias: false)
        _qNorm.wrappedValue = SharpAIErgoRMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        _kNorm.wrappedValue = SharpAIErgoRMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let qkv = wqkv(x).reshaped(b, l, heads + 2 * kvHeads, headDim)
        let parts = split(qkv, indices: [heads, heads + kvHeads], axis: 2)
        var q = qNorm(parts[0]).transposed(0, 2, 1, 3)
        var k = kNorm(parts[1]).transposed(0, 2, 1, 3)
        let v = parts[2].transposed(0, 2, 1, 3)

        if let rope {
            let offset = cache?.ropeOffset
            q = applyRotaryPosition(rope, to: q.asType(.float32), offset: offset).asType(x.dtype)
            k = applyRotaryPosition(rope, to: k.asType(.float32), offset: offset).asType(x.dtype)
        }
        if let qkScale {
            let s = MLXArray(qkScale).asType(q.dtype)
            q = q * s
            k = k * s
        }

        let out = attentionWithCacheUpdate(
            queries: q, keys: k, values: v, cache: cache, scale: scale, mask: mask)
        return wo(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

/// Dense MLP of the leading layers: `up`, relu², `down`. No gate.
final class SharpAIErgoDenseMLP: Module, UnaryLayer {
    @ModuleInfo(key: "up") var up: Linear
    @ModuleInfo(key: "down") var down: Linear

    init(_ config: SharpAIErgoConfiguration) {
        _up.wrappedValue = Linear(config.hiddenSize, config.denseIntermediateSize, bias: false)
        _down.wrappedValue = Linear(config.denseIntermediateSize, config.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(relu2(up(x)))
    }
}

final class SharpAIErgoMoE: Module, UnaryLayer {
    @ModuleInfo(key: "gate_kernel") var gateKernel: Linear
    @ParameterInfo(key: "router_bias") var routerBias: MLXArray
    /// Gate aliased to up, so `relu(up) * up` is relu²(up).
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "expert_output_norm") var expertOutputNorm: SharpAIErgoScale
    @ModuleInfo(key: "shared_up_proj") var sharedUpProj: Linear
    @ModuleInfo(key: "shared_down_proj") var sharedDownProj: Linear
    @ModuleInfo(key: "shared_expert_output_norm") var sharedExpertOutputNorm: SharpAIErgoScale
    let topK: Int
    let routedScalingFactor: Float
    let eps: Float

    init(_ config: SharpAIErgoConfiguration) {
        topK = config.numExpertsPerTok
        routedScalingFactor = config.routedScalingFactor
        eps = config.rmsNormEps
        _gateKernel.wrappedValue = Linear(config.hiddenSize, config.numExperts, bias: false)
        _routerBias.wrappedValue = MLXArray.zeros([config.numExperts])
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts, activation: relu, gateIsUp: true)
        _expertOutputNorm.wrappedValue = SharpAIErgoScale([config.numExperts, config.hiddenSize])
        _sharedUpProj.wrappedValue = Linear(
            config.hiddenSize, config.sharedIntermediateSize, bias: false)
        _sharedDownProj.wrappedValue = Linear(
            config.sharedIntermediateSize, config.hiddenSize, bias: false)
        _sharedExpertOutputNorm.wrappedValue = SharpAIErgoScale([config.hiddenSize])
        super.init()
    }

    /// Sigmoid router scores in float32, and the same plus the bias, which picks the experts.
    func routerScores(_ x: MLXArray) -> (scores: MLXArray, biased: MLXArray) {
        let logits = matmul(x.asType(.float32), gateKernel.weight.asType(.float32).T)
        let scores = sigmoid(logits)
        return (scores, scores + routerBias.asType(.float32))
    }

    /// The bias picks the experts but does not weight them.
    func route(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        let (scores, biased) = routerScores(x)
        let indices = argPartition(-biased, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        var weights = takeAlong(scores, indices, axis: -1)
        weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-20) * routedScalingFactor
        return (indices, weights.asType(x.dtype).asType(.float32))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = route(x)
        let expertOut = switchMLP(x, indices)
        let expertScale = expertOutputNorm.scale[indices].asType(.float32)
        let normed = (ergoRMS(expertOut, eps: eps) * expertScale).asType(x.dtype)
        let routed = (normed.asType(.float32) * expandedDimensions(weights, axis: -1))
            .sum(axis: -2).asType(x.dtype)
        let shared = sharedDownProj(relu2(sharedUpProj(x)))
        let sharedScale = sharedExpertOutputNorm.scale.asType(.float32)
        let sharedNormed = (ergoRMS(shared, eps: eps) * sharedScale).asType(x.dtype)
        return routed + sharedNormed
    }
}

final class SharpAIErgoDecoderLayer: Module {
    @ModuleInfo(key: "attention") var attention: SharpAIErgoAttention
    /// `SharpAIErgoDenseMLP` for the leading dense layers, `SharpAIErgoMoE` after them.
    @ModuleInfo(key: "feed_forward") var feedForward: Module & UnaryLayer
    @ModuleInfo(key: "attention_norm") var attentionNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "post_attention_norm") var postAttentionNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "post_ffn_norm") var postFFNNorm: SharpAIErgoRMSNorm
    @ModuleInfo(key: "post_attention_residual") var postAttentionResidual: SharpAIErgoScale
    @ModuleInfo(key: "post_ffn_residual") var postFFNResidual: SharpAIErgoScale
    /// Later MoE layers, nearest first, for expert prefetch during streamed decode.
    var lookaheadLinks: [SharpAIErgoLookaheadLink] = []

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

    /// `h` is the float32 residual stream; the branches run in `branchDType`.
    func callAsFunction(
        _ h: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        branchDType: DType
    ) -> MLXArray {
        var a = attention(attentionNorm(h).asType(branchDType), mask: mask, cache: cache)
        a = postAttentionNorm(a.asType(.float32))
        let h = postAttentionResidual.gate(a, residual: h)
        if !lookaheadLinks.isEmpty, h.dim(1) == 1, SwitchGLU.lookaheadActive,
            let moe = feedForward as? SharpAIErgoMoE
        {
            moe.switchMLP.lookahead = lookaheadLinks.map {
                ExpertLookahead(
                    predicted: $0.predict(h, branchDType: branchDType), target: $0.next.switchMLP)
            }
        }
        var f = feedForward(ffnNorm(h).asType(branchDType))
        f = postFFNNorm(f.asType(.float32))
        return postFFNResidual.gate(f, residual: h)
    }
}

/// Guesses a later MoE layer's experts by running its norm and router on this layer's
/// post-attention residual, as that layer would on its own.
final class SharpAIErgoLookaheadLink {
    let norm: SharpAIErgoRMSNorm
    let next: SharpAIErgoMoE
    let topK: Int

    init(norm: SharpAIErgoRMSNorm, next: SharpAIErgoMoE, topK: Int) {
        self.norm = norm
        self.next = next
        self.topK = topK
    }

    func predict(_ h: MLXArray, branchDType: DType) -> MLXArray {
        let biased = next.routerScores(norm(h).asType(branchDType)).biased
        return argPartition(-biased, kth: topK - 1, axis: -1)[.ellipsis, ..<topK].flattened()
    }
}

final class SharpAIErgoInner: Module, StreamableMoE {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    /// SSD streaming happens inside SwitchGLU; this flag only tells the server it applies.
    var streamExperts = false
    let layers: [SharpAIErgoDecoderLayer]
    let norm: SharpAIErgoRMSNorm
    let configuration: SharpAIErgoConfiguration

    init(_ config: SharpAIErgoConfiguration) {
        configuration = config
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        layers = (0 ..< config.hiddenLayers).map { SharpAIErgoDecoderLayer(config, layer: $0) }
        norm = SharpAIErgoRMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
        linkLookahead(
            topK: SwitchGLU.lookaheadTopK, depth: SwitchGLU.lookaheadDepth,
            minLayer: SwitchGLU.lookaheadMinLayer)
    }

    /// Each MoE layer guesses the experts of the next `depth` MoE layers from `minLayer` on
    /// (`MLX_MOE_PREFETCH_TOPK`, `_DEPTH`, `_MIN_LAYER`). `topK` 0 removes the links.
    func linkLookahead(topK: Int, depth: Int, minLayer: Int) {
        for layer in layers { layer.lookaheadLinks = [] }
        let k = min(topK, configuration.numExperts)
        guard k > 0 else { return }
        for i in layers.indices where layers[i].feedForward is SharpAIErgoMoE {
            for j in i + 1 ..< min(i + 1 + depth, layers.count) where j >= minLayer {
                guard let next = layers[j].feedForward as? SharpAIErgoMoE else { continue }
                layers[i].lookaheadLinks.append(
                    SharpAIErgoLookaheadLink(norm: layers[j].ffnNorm, next: next, topK: k))
            }
        }
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs).asType(.float32)
        let branchDType = layers.first?.attention.wo.weight.dtype ?? .bfloat16
        let firstGlobal = layers.indices.first { layers[$0].attention.attentionType == .global }
        let firstSliding = layers.indices.first { layers[$0].attention.attentionType == .sliding }
        let globalMask = createAttentionMask(h: h, cache: firstGlobal.flatMap { cache?[$0] })
        let slidingMask = createAttentionMask(
            h: h, cache: firstSliding.flatMap { cache?[$0] },
            windowSize: configuration.slidingWindow)
        for (i, layer) in layers.enumerated() {
            let mask = layer.attention.attentionType == .global ? globalMask : slidingMask
            h = layer(h, mask: mask, cache: cache?[i], branchDType: branchDType)
            // The GPU runs this layer while the CPU builds the next (`MLX_MOE_PIPELINE`).
            if SwitchGLU.pipelineDecode, h.dim(1) == 1, ExpertStreamingConfig.shared.isEnabled {
                asyncEval(h)
            }
        }
        return norm(h)
    }
}

final class SharpAIErgoModel: Module, LLMModel {
    /// Calls are compact JSON between `<ctrl3>` and `<ctrl4>`.
    var toolCallFormat: ToolCallFormat? { .ergo }

    let configuration: SharpAIErgoConfiguration
    let vocabularySize: Int
    let kvHeads: [Int]
    let model: SharpAIErgoInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ configuration: SharpAIErgoConfiguration) {
        self.configuration = configuration
        self.vocabularySize = configuration.vocabularySize
        self.kvHeads = Array(repeating: configuration.kvHeads, count: configuration.hiddenLayers)
        self.model = SharpAIErgoInner(configuration)
        if !configuration.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(
                configuration.hiddenSize, configuration.vocabularySize, bias: false)
        }
        super.init()
    }

    /// Logits as the reference computes them: the final hidden state rounded to bf16, then a
    /// float32 matmul (the sanitizer stores lm_head in float32).
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let h = model(inputs, cache: cache)
        guard let lmHead else {
            return model.embedTokens.asLinear(h)
        }
        return lmHead(h.asType(.bfloat16).asType(.float32))
    }

    /// Rotating caches of `local_attention_window` for sliding layers, standard ones for global.
    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try (0 ..< configuration.hiddenLayers).map { layer in
            configuration.attentionType(layer: layer) == .global
                ? try makeAttentionKVCache(parameters: parameters)
                : try makeSlidingWindowKVCache(
                    parameters: parameters, window: configuration.slidingWindow)
        }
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

extension SharpAIErgoModel: LoRAModel {
    var loraLayers: [Module] {
        model.layers
    }
}

extension SharpAIErgoModel: StackedExpertNaming {
    /// `model.layers.N.feed_forward.switch_mlp.<proj>` streams from the shard's
    /// `layers.N.feed_forward.up_proj` (gate and up) or `.down_proj`.
    func stackedExpertWeightKey(switchLinearPath path: String) -> String? {
        guard path.hasPrefix("model."), let marker = path.range(of: ".switch_mlp.") else {
            return nil
        }
        let owner = path[path.index(path.startIndex, offsetBy: 6) ..< marker.lowerBound]
        switch path[marker.upperBound...] {
        case "gate_proj", "up_proj": return owner + ".up_proj"
        case "down_proj": return owner + ".down_proj"
        default: return nil
        }
    }
}
