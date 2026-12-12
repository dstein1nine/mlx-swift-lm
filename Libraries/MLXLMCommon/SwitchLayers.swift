import Foundation
@preconcurrency import MLX
import MLXNN

// Port of https://github.com/ml-explore/mlx-examples/blob/main/llms/mlx_lm/models/switch_layers.py

public let compiledSiluProduct: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    MLXNN.silu(gate) * up
}

public let compiledGeluApproximateProduct: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    geluApproximate(gate) * up
}

public let weightedExpertSum: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { outputs, weights in
    (outputs * MLX.expandedDimensions(weights, axis: -1)).sum(axis: -2)
}

public func gatherSort(x: MLXArray, indices: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
    let m = indices.dim(-1)
    let indices = indices.flattened()
    let order = argSort(indices)
    let inverseOrder = argSort(order)

    return (
        x.flattened(start: 0, end: -3)[order.floorDivide(m)],
        indices[order],
        inverseOrder
    )
}

/// Capacity of the per-layer SSD persistent expert buffers for a call routing
/// `needed` expert slots. Regrows when the buffers are smaller than `needed`.
package func persistentBufferPlan(allocated: Int?, needed: Int) -> (regrow: Bool, capacity: Int) {
    guard let allocated else { return (false, needed) }
    return allocated < needed ? (true, needed) : (false, allocated)
}

public func scatterUnsort(x: MLXArray, invOrder: MLXArray, shape: [Int]? = nil) -> MLXArray {
    var x = x[invOrder]
    if let shape {
        x = unflatten(x, axis: 0, shape: shape)
    }
    return x
}


// Shared struct for expert range tracking across projections
public struct ExpertRange: Sendable {
    public let id: Int
    public let start: Int
    public let end: Int
}

/// Fused inverse-permutation and weighted reduction for sorted MoE rows.
///
/// `SwitchGLU` sorts expert assignments before its gathered matrix
/// multiplications. The established path restores a full
/// `[tokens, topK, hidden]` tensor and then reduces `topK`. This kernel reads
/// the sorted rows through the inverse permutation and writes
/// `[tokens, hidden]` directly, avoiding that intermediate allocation.
private let weightedExpertUnsortKernel = MLXFast.metalKernel(
    name: "weighted_expert_unsort",
    inputNames: ["sorted_outputs", "inverse_order", "weights"],
    outputNames: ["output"],
    source: """
            uint feature = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y;

            T accumulator = (T)0;
            const uint assignment_base = token * (uint)K;
            for (uint slot = 0; slot < (uint)K; ++slot) {
                const uint assignment = assignment_base + slot;
                const uint sorted_row = (uint)inverse_order[assignment];
                // Match the legacy bfloat16 multiply-then-reduce rounding.
                const T weighted = (T)(
                    (float)sorted_outputs[sorted_row * threads_per_grid.x + feature]
                    * (float)weights[assignment]);
                accumulator = accumulator + weighted;
            }
            output[token * threads_per_grid.x + feature] = accumulator;
        """,
    ensureRowContiguous: true)

/// Reduce sorted top-8 bfloat16 expert rows without materializing their
/// unsorted assignment tensor. Callers must retain the established path for
/// every unsupported dtype, shape, or training topology.
package func weightedExpertUnsort(
    sortedOutputs: MLXArray,
    inverseOrder: MLXArray,
    weights: MLXArray
) -> MLXArray {
    let hidden = sortedOutputs.dim(1)
    precondition(
        sortedOutputs.ndim == 2 && hidden.isMultiple(of: 64)
            && sortedOutputs.dtype == .bfloat16,
        "weightedExpertUnsort requires bfloat16 [assignments, hidden], hidden % 64 == 0")
    precondition(
        inverseOrder.ndim == 1 && inverseOrder.dtype == .uint32,
        "weightedExpertUnsort requires flat uint32 inverse order")
    precondition(
        weights.ndim == 2 && weights.dim(1) == 8 && weights.size >= 64
            && weights.dtype == .bfloat16,
        "weightedExpertUnsort requires sorted-prefill bfloat16 [tokens, 8]")
    precondition(
        sortedOutputs.dim(0) == weights.size && inverseOrder.size == weights.size,
        "weightedExpertUnsort assignment counts must match")

    let tokens = weights.dim(0)
    return weightedExpertUnsortKernel(
        [sortedOutputs, inverseOrder, weights],
        template: [("T", sortedOutputs.dtype), ("K", 8)],
        grid: (hidden, tokens, 1),
        threadGroup: (64, 4, 1),
        outputShapes: [[tokens, hidden]],
        outputDTypes: [.bfloat16]
    )[0]
}

// MARK: - SwitchGLU

open class SwitchGLU: Module, @unchecked Sendable {
    @ModuleInfo(key: "gate_proj") public var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") public var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") public var downProj: SwitchLinear

    let inputDims: Int
    let hiddenDims: Int
    let numExperts: Int
    let activation: (MLXArray) -> MLXArray
    let activationProduct: (@Sendable (MLXArray, MLXArray) -> MLXArray)?
    /// The gate projection holds the up weights (Amazon Ergo: `relu(u) * u = relu²(u)`), so the
    /// SSD paths read and multiply only up and pass its output as the gate.
    public let gateIsUp: Bool

    /// `activation(gate) * up`, as one compiled dispatch when a fused product was supplied.
    @inline(__always)
    func activated(_ gate: MLXArray, _ up: MLXArray) -> MLXArray {
        if let activationProduct { return activationProduct(gate, up) }
        return activation(gate) * up
    }

    // ── Async pipeline state (SSD streaming optimization) ──
    // Persistent buffers: allocated once per layer, reused across tokens.
    // Avoids per-token buffer allocation + eval overhead.
    private var _persistentGate: [MLXArray]?
    private var _persistentUp: [MLXArray]?
    private var _persistentDown: [MLXArray]?
    // Previous token's expert routing per layer for speculative prefetch.
    private var _previousExpertIds: [Int]?

    // ── Cache-slot tunable (env-tunable via `MLX_MOE_CACHE_SLOTS=N`) ──
    // Number of resident expert slots used by SSD-streaming paths that keep
    // experts cached across tokens. Default 16 is a good balance for top-k=8
    // routing on Apple Silicon: enough slack for prev-token spec prefetch +
    // current-token misses without over-pressuring the unified-memory
    // allocator. Larger values trade RAM for hit-rate. Minimum is 6 (must
    // accommodate top-k plus a small eviction margin).
    static let MAX_CACHE_SLOTS: Int = {
        if let v = ProcessInfo.processInfo.environment["MLX_MOE_CACHE_SLOTS"],
           let n = Int(v), n >= 6 {
            return n
        }
        return 16
    }()

    /// Experts to prefetch for the next MoE layer during decode, guessed by running that
    /// layer's router early. Default 6 (K2.6: 2.87 -> 3.05 tok/s); 0 disables.
    /// `MLX_MOE_PREFETCH_TOPK=N`.
    public static let lookaheadTopK: Int =
        Int(ProcessInfo.processInfo.environment["MLX_MOE_PREFETCH_TOPK"] ?? "") ?? 6

    /// First layer index to prefetch for; early layers predict poorly. Default 7.
    /// `MLX_MOE_PREFETCH_MIN_LAYER=N`.
    public static let lookaheadMinLayer: Int =
        Int(ProcessInfo.processInfo.environment["MLX_MOE_PREFETCH_MIN_LAYER"] ?? "") ?? 7

    /// Submit each decoder layer's output as soon as it is built during streaming decode,
    /// so the GPU runs a layer's experts while the CPU builds the next layer's attention.
    /// Otherwise that work waits for the next router's `asyncEval`. On by default;
    /// `MLX_MOE_PIPELINE=0` disables.
    public static let pipelineDecode: Bool = {
        let v = ProcessInfo.processInfo.environment["MLX_MOE_PIPELINE"] ?? "1"
        return v == "1" || v.lowercased() == "true"
    }()

    /// True when MoE layers take the stacked streaming path, the only consumer of `lookahead`.
    public static var lookaheadActive: Bool {
        lookaheadTopK > 0 && useStackedBuffers && ExpertStreamingConfig.shared.isEnabled
    }

    /// How many MoE layers ahead to guess. Each layer guesses for the next `depth` layers;
    /// nearer, fresher guesses only add experts not already resident or claimed.
    /// `MLX_MOE_PREFETCH_DEPTH=N`, default 1.
    public static let lookaheadDepth: Int =
        max(1, Int(ProcessInfo.processInfo.environment["MLX_MOE_PREFETCH_DEPTH"] ?? "") ?? 1)

    static let prefetchQueue = DispatchQueue(label: "mlx.moe.prefetch", qos: .userInitiated)

    /// Guesses for later layers' experts, set by the model before this layer runs.
    public var lookahead: [ExpertLookahead] = []

    /// On prompt chunks, read the next layer's predicted experts in the background while
    /// this layer and the next one's attention compute. `MLX_MOE_PROMPT_PIPELINE=0` disables.
    public static let promptPipeline: Bool = {
        let v = ProcessInfo.processInfo.environment["MLX_MOE_PROMPT_PIPELINE"] ?? "1"
        return v == "1" || v.lowercased() == "true"
    }()

    /// Shortest prompt chunk the pipeline runs on. Below it a layer uses only some of its
    /// experts and wrong guesses cost more reads than the overlap saves (Kimi K2.6: ~140
    /// tokens 5-18% slower, ~540 even, 1K 7% faster, 4K 30%). `MLX_MOE_PROMPT_PIPELINE_MIN_TOKENS=N`.
    nonisolated(unsafe) public static var promptPipelineMinTokens: Int =
        Int(ProcessInfo.processInfo.environment["MLX_MOE_PROMPT_PIPELINE_MIN_TOKENS"] ?? "") ?? 512

    /// Whether a model should set `promptLookahead` for a prompt chunk of `tokens` tokens.
    public static func usesPromptPipeline(tokens: Int) -> Bool {
        promptPipeline && tokens >= promptPipelineMinTokens && ExpertStreamingConfig.shared.isEnabled
    }

    /// Router guesses per token for the prompt pipeline; nil uses the model's top-k.
    /// `MLX_MOE_PROMPT_PREDICT_K=N`.
    public static let promptPredictTopK: Int? =
        Int(ProcessInfo.processInfo.environment["MLX_MOE_PROMPT_PREDICT_K"] ?? "").flatMap {
            $0 > 0 ? $0 : nil
        }

    /// The next layer's experts for this prompt chunk, guessed by running its router on
    /// this layer's hidden state. Set by the model before this layer runs.
    public var promptLookahead: ExpertLookahead?
    /// Experts the previous layer is reading for this one.
    private var promptPrefetch: PromptPrefetch?

    /// Background reads claimed for this layer during the current token, oldest first.
    private var _pendingPrefetches: [PendingPrefetch] = []
    /// Reads for wrong guesses that were still running when routing resolved.
    private var _stalePrefetches: [PendingPrefetch] = []

    // ── Stacked-buffer fused-matmul fast path (default when streaming; MLX_MOE_STACKED=0 disables) ──
    // When enabled, allocate a single stacked weight buffer of shape
    // `[CACHE_SLOTS, intermediate, hidden]` per projection (instead of
    // CACHE_SLOTS individual `[1, intermediate, hidden]` buffers) and
    // populate slots via `MLXFast.preadIntoOffset`, which writes one
    // expert into a byte-offset region of the stacked tensor in place.
    //
    // The win is dispatch reduction: `gatherQuantizedMM` runs ONCE per
    // projection per layer (using `rhsIndices = slotPerToken`), instead
    // of `top_k` separate dispatches per projection per layer. On Apple
    // Silicon each Metal dispatch carries ~30 µs of CPU→GPU
    // encode/submit overhead, which dominates per-token compute on
    // SSD-streamed MoE models.
    //
    // Eligible layers: all 3 projections quantized + SSD streaming
    // resolveable + `idx.size <= 32` (single-token generation). Anything
    // else falls through to the existing N-buffer path. On by default;
    // MLX_MOE_STACKED=0 restores the legacy N-buffer path.
    private static let syncBeforeMissReads: Bool = {
        let v = ProcessInfo.processInfo.environment["MLX_MOE_MISS_SYNC"] ?? ""
        return v == "1" || v.lowercased() == "true"
    }()

    nonisolated(unsafe) package static var useStackedBuffers: Bool = {
        let v = ProcessInfo.processInfo.environment["MLX_MOE_STACKED"] ?? ""
        return !(v == "0" || v.lowercased() == "false")
    }()
    private var _stackedGate: MLXArray?
    private var _stackedUp: MLXArray?
    private var _stackedDown: MLXArray?
    // Which expert sits in each stacked slot; created on cold init.
    private var _slotTable: ExpertSlotTable?
    /// GPU copies of the slot table (`MLX_MOE_GPU_SLOTS=1`): expert -> slot and slot -> expert.
    /// The expert matmuls read their slots from these instead of arrays built on the CPU each
    /// layer, the first step toward building a token's graph without waiting on the router.
    private var _expertToSlot: MLXArray?
    private var _slotToExpert: MLXArray?
    static let gpuSlotTable =
        ProcessInfo.processInfo.environment["MLX_MOE_GPU_SLOTS"] == "1" || runAhead
    /// Run-ahead decode (`MLX_MOE_RUN_AHEAD=1`): the layer does not wait for its routing.
    /// A worker resolves slots and reads misses when the GPU signals the routing is done,
    /// and the expert matmuls wait on the GPU for the worker's signal, so the CPU builds
    /// the whole token without blocking. Only without cross-layer prefetch.
    static let runAhead = ProcessInfo.processInfo.environment["MLX_MOE_RUN_AHEAD"] == "1"
    /// One serial queue for every layer's run-ahead job: jobs run in layer order and the
    /// slot tables are only ever touched from one thread while a token is in flight.
    static let runAheadQueue = DispatchQueue(label: "mlx.moe.run-ahead", qos: .userInteractive)
    private var _runAheadEvent: GPUEvent?
    private var _runAheadValue: UInt64 = 0
    /// The newest ready value built for this layer, read by its queued jobs to tell a job
    /// whose graph will never run (request cancelled mid-token) from one still on its way.
    private let _runAheadLatest = RunAheadLatest()
    private var _streamLayer = -1
    // Bytes per expert slab in a stacked buffer; computed once on cold init.
    private var _stackedBytesPerExpert: Int = 0
    private var _stackedDownBytesPerExpert: Int = 0

    // ── Fused gate+up SwiGLU mode (env-gated MLX_MOE_FUSE_GATEUP=1) ──
    // SwiGLU MLP is `silu(gate(x)) * up(x)`; gate and up are independent
    // matmuls of identical shape. When enabled (and useStackedBuffers is
    // also enabled), allocate ONE combined buffer of shape
    // `[CACHE_SLOTS, 2 * intermediate, hidden]` and write each expert's
    // gate weights into the first half of its slot and up weights into
    // the second half (offsets `slot * 2 * bpe` and `slot * 2 * bpe + bpe`).
    // A single `gatherQuantizedMM` then produces `[..., 2 * intermediate]`,
    // which is split into the two halves and fed into `silu(g) * u`.
    //
    // Saves ONE projection-level dispatch per layer per token (the gate
    // and up matmuls collapse into one). Requires useStackedBuffers; no
    // effect on the legacy N-buffer or non-stacked paths.
    private static let useFusedGateUp: Bool = {
        let v = ProcessInfo.processInfo.environment["MLX_MOE_FUSE_GATEUP"] ?? ""
        return v == "1" || v.lowercased() == "true"
    }()
    /// The fused mode runs gate and up as one matmul with one global scale per slot, so it
    /// cannot serve NVFP4 experts, whose gate and up each carry their own per-expert scale.
    private var fusesGateUp: Bool {
        guard SwitchGLU.useFusedGateUp, !gateIsUp else { return false }
        let hasGlobalScale = [gateProj, upProj].contains {
            ($0 as? QuantizedSwitchLinear)?.globalScale != nil
        }
        return !hasGlobalScale
    }
    private var _stackedGateUp: MLXArray?
    // Pre-concatenated gate+up scales/biases along the intermediate axis,
    // computed once at cold init so the runtime `MLX.take` is a single op.
    private var _combinedGateUpScales: MLXArray?
    private var _combinedGateUpBiases: MLXArray?
    // Bytes for ONE projection (gate or up) per slot in the combined buffer;
    // total bytes per slot = 2 * _stackedGateUpBytesPerProj.
    private var _stackedGateUpBytesPerProj: Int = 0

    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = MLXNN.silu
        self.activationProduct = compiledSiluProduct
        self.gateIsUp = false

        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)
        super.init()
    }

    /// Stacked-buffer fused-matmul fast path. Returns nil if the layer is not
    /// eligible (any projection is non-quantized, missing SSD info, idx.size > 32,
    /// or no slot is available); the caller then falls through to the existing
    /// N-buffer path.
    ///
    /// Cold path allocates one `[CACHE_SLOTS, intermediate, hidden]` weight
    /// buffer per projection. Subsequent calls reuse the buffer; an LRU array
    /// rotates slot occupants; misses are written via `MLXFast.preadIntoOffset`
    /// directly into the slot's byte region. Compute issues a single
    /// `gatherQuantizedMM` per projection per layer (vs. `top_k` per projection
    /// in the legacy path).
    private func runStackedFastPath(x: MLXArray, indices: MLXArray) -> MLXArray? {
        var x = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = true  // SSD path always sorts so expert ranges are contiguous
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }
        guard idx.size <= 32,
              gateProj is QuantizedSwitchLinear,
              upProj is QuantizedSwitchLinear,
              downProj is QuantizedSwitchLinear,
              gateProj.resolveSSDInfo() != nil,
              upProj.resolveSSDInfo() != nil,
              downProj.resolveSSDInfo() != nil else {
            return nil  // ineligible — fall through to legacy path
        }
        endPromptPipeline()

        let CACHE_SLOTS = SwitchGLU.MAX_CACHE_SLOTS
        let isFused = fusesGateUp

        if _stackedGate == nil && _stackedGateUp == nil {
            // Each file slab must fill exactly one slot, or reads land in the wrong place.
            guard let probe = try? makeExpertUnit(0),
                  zip(probe.extents, [gateProj, upProj, downProj]).allSatisfy({
                      $0.length == $1.weight.nbytes / $1.weight.dim(0)
                  }) else {
                return nil
            }
            if isFused {
                // Combined gate+up buffer: shape [CACHE_SLOTS, 2*intermediate, hidden].
                _stackedGateUp = MLXArray.zeros(
                    [CACHE_SLOTS, 2 * gateProj.weight.dim(1), gateProj.weight.dim(2)]
                ).asType(gateProj.weight.dtype)
                _stackedDown = MLXArray.zeros(
                    [CACHE_SLOTS, downProj.weight.dim(1), downProj.weight.dim(2)]
                ).asType(downProj.weight.dtype)
                // Pre-concatenate gate+up scales/biases (one-time at cold init).
                if let qGate = gateProj as? QuantizedSwitchLinear, let qUp = upProj as? QuantizedSwitchLinear {
                    _combinedGateUpScales = MLX.concatenated([qGate.scales, qUp.scales], axis: 1)
                    if let gb = qGate.biases, let ub = qUp.biases {
                        _combinedGateUpBiases = MLX.concatenated([gb, ub], axis: 1)
                    }
                }
                var coldEvalList: [MLXArray] = [idx, _stackedGateUp!, _stackedDown!, _combinedGateUpScales!]
                if let cb = _combinedGateUpBiases { coldEvalList.append(cb) }
                MLX.eval(coldEvalList)
                _stackedGateUpBytesPerProj = _stackedGateUp!.nbytes / CACHE_SLOTS / 2
                _stackedBytesPerExpert = _stackedGateUpBytesPerProj
                _stackedDownBytesPerExpert = _stackedDown!.nbytes / CACHE_SLOTS
            } else {
                _stackedUp = MLXArray.zeros(
                    [CACHE_SLOTS, upProj.weight.dim(1), upProj.weight.dim(2)]
                ).asType(upProj.weight.dtype)
                _stackedGate =
                    gateIsUp
                    ? _stackedUp
                    : MLXArray.zeros(
                        [CACHE_SLOTS, gateProj.weight.dim(1), gateProj.weight.dim(2)]
                    ).asType(gateProj.weight.dtype)
                _stackedDown = MLXArray.zeros(
                    [CACHE_SLOTS, downProj.weight.dim(1), downProj.weight.dim(2)]
                ).asType(downProj.weight.dtype)
                MLX.eval([idx, _stackedGate!, _stackedUp!, _stackedDown!])
                _stackedBytesPerExpert = _stackedGate!.nbytes / CACHE_SLOTS
                _stackedDownBytesPerExpert = _stackedDown!.nbytes / CACHE_SLOTS
            }
            _slotTable = ExpertSlotTable(
                capacity: CACHE_SLOTS, policy: LRUResidencyPolicy(),
                predictor: PreviousTokenPredictor())
            if SwitchGLU.gpuSlotTable, let q = gateProj as? QuantizedSwitchLinear {
                _expertToSlot = MLXArray.zeros([q.scales.dim(0)], type: UInt32.self)
                _slotToExpert = MLXArray.zeros([CACHE_SLOTS], type: UInt32.self)
                MLX.eval([_expertToSlot!, _slotToExpert!])
            }
            _streamLayer = StreamEngine.shared.registerLayer()
        } else {
            // Warm path: kick off GPU work asynchronously while we
            // speculatively prefetch the prev-token's experts. The pread
            // overlaps with the GPU-side resolution of `idx`.
            asyncEval([idx] + lookahead.map(\.predicted))
        }
        let table = _slotTable!
        for stale in _stalePrefetches { table.release(stale.waitAll()) }
        _stalePrefetches = []
        table.beginToken()

        // Previous-token prediction; it never fires under LRU (those experts are still resident).
        if SwitchGLU.lookaheadTopK == 0 {
            let predicted = table.claimPredicted()
            if !predicted.isEmpty {
                StreamEngine.shared.read(
                    placementJobs(predicted, isFused: isFused), units: predicted.count, kind: .prefetch)
            }
        }
        let ahead = lookahead
        lookahead = []

        if idx.size == 0 {
            var outShape = x.shape
            outShape[outShape.count - 1] = downProj.outputDims
            let result = MLXArray.zeros(outShape).asType(.float16)
            if doSort {
                return MLX.squeezed(scatterUnsort(x: result, invOrder: inverseOrder, shape: indices.shape), axis: -2)
            }
            return MLX.squeezed(result, axis: -2)
        }

        // One token only: a few-token chunk can route to more distinct experts than there are
        // slots, which the synchronous path answers by falling back to the legacy path.
        let oneToken = indices.size == indices.dim(-1)
        if SwitchGLU.runAhead, oneToken, ahead.isEmpty, let e2s = _expertToSlot, let s2e = _slotToExpert {
            return runAheadExperts(
                x: x, idx: idx, indices: indices, inverseOrder: inverseOrder, doSort: doSort,
                isFused: isFused, table: table, e2s: e2s, s2e: s2e)
        }

        // Parse routing — `idx.asArray()` is the actual sync point on GPU.
        // By now, GPU work (current attention + router) is mostly done, AND
        // most of this token's experts are already in cache via spec prefetch.
        let cpuIndices = idx.asArray(UInt32.self)
        let aheadExperts = ahead.map { ($0.target, $0.predicted.asArray(Int32.self).map(Int.init)) }
        var ranges = [ExpertRange]()
        var startIdx = 0
        while startIdx < cpuIndices.count {
            let eid = Int(cpuIndices[startIdx])
            var endIdx = startIdx + 1
            while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
            ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
            startIdx = endIdx
        }

        var reserved = Set<Int>()
        let needed = Set(ranges.map { $0.id })
        for pending in _pendingPrefetches {
            let settled = pending.settle(needed: needed)
            table.release(settled.release)
            reserved.formUnion(settled.inFlight)
            if !settled.inFlight.isEmpty { _stalePrefetches.append(pending) }
        }
        _pendingPrefetches = []
        guard let resolution = table.resolve(ranges.map { $0.id }, reserved: reserved) else { return nil }
        let slotForRange = resolution.slots
        StreamEngine.shared.recordResolution(
            hits: ranges.count - resolution.misses.count, misses: resolution.misses.count)

        if !resolution.misses.isEmpty {
            // The idx readback above already waited for every earlier use of these slots:
            // this token's routing depends on all layers of the previous token.
            // MLX_MOE_MISS_SYNC=1 drains the GPU anyway, for graphs outside that chain.
            if SwitchGLU.syncBeforeMissReads {
                Stream.gpu.synchronize()
            }
            StreamEngine.shared.read(
                placementJobs(resolution.misses, isFused: isFused),
                units: resolution.misses.count, kind: .miss)
        }
        // Later layers' reads overlap the compute in between. Nearest first: the
        // prefetch queue is FIFO.
        for (target, experts) in aheadExperts {
            target.prefetchAhead(experts)
        }

        // ── Build slotPerToken + slotExperts arrays for fused compute ──
        let slotPerToken: MLXArray
        let slotExpertsMLX: MLXArray
        if let e2s = _expertToSlot, let s2e = _slotToExpert {
            // The routing readback above means this layer's previous use (last token) is done,
            // so the tables can be rewritten in place, like the slot weight buffers.
            let e2sPtr = UnsafeMutableRawPointer(mutating: e2s.unsafeDataPointerWithoutEval!)
                .assumingMemoryBound(to: UInt32.self)
            let s2ePtr = UnsafeMutableRawPointer(mutating: s2e.unsafeDataPointerWithoutEval!)
                .assumingMemoryBound(to: UInt32.self)
            for (slot, expert) in table.occupant.enumerated() {
                s2ePtr[slot] = UInt32(expert ?? 0)
                if let expert { e2sPtr[expert] = UInt32(slot) }
            }
            slotPerToken = MLX.take(e2s, idx.flattened().asType(.uint32), axis: 0)
            slotExpertsMLX = s2e
        } else {
            var slotPerTokenArr = [Int32](repeating: 0, count: cpuIndices.count)
            for (rIdx, r) in ranges.enumerated() {
                let s = Int32(slotForRange[rIdx])
                for t in r.start..<r.end { slotPerTokenArr[t] = s }
            }
            slotPerToken = MLXArray(slotPerTokenArr).asType(.uint32)
            slotExpertsMLX = MLXArray(table.occupant.map { Int32($0 ?? 0) }).asType(.uint32)
        }

        // ── Fused compute: ONE gatherQuantizedMM per projection ──
        let intermediate: MLXArray
        if isFused {
            // SINGLE matmul over combined gate+up buffer; split the output into halves.
            let (xGate, xUp) = self.runFusedGateUpMatmul(
                x: x,
                gateProj: gateProj,
                slotPerToken: slotPerToken,
                slotExpertsMLX: slotExpertsMLX)
            intermediate = activated(xGate, xUp)
        } else {
            let xGate =
                gateIsUp
                ? nil
                : (gateProj as! QuantizedSwitchLinear).computeExpertsFused(
                    x, stackedBuffer: _stackedGate!, slotPerToken: slotPerToken,
                    slotExpertsMLX: slotExpertsMLX)
            let xUp = (upProj as! QuantizedSwitchLinear).computeExpertsFused(
                x, stackedBuffer: _stackedUp!, slotPerToken: slotPerToken, slotExpertsMLX: slotExpertsMLX)
            intermediate = activated(xGate ?? xUp, xUp)
        }
        x = (downProj as! QuantizedSwitchLinear).computeExpertsFused(
            intermediate, stackedBuffer: _stackedDown!, slotPerToken: slotPerToken,
            slotExpertsMLX: slotExpertsMLX)

        if doSort {
            return MLX.squeezed(scatterUnsort(x: x, invOrder: inverseOrder, shape: indices.shape), axis: -2)
        }
        return MLX.squeezed(x, axis: -2)
    }

    /// The run-ahead form of the expert step (`MLX_MOE_RUN_AHEAD=1`). The GPU signals when
    /// this layer's routing is done; a job on `runAheadQueue` reads it, resolves slots, reads
    /// the misses into the slot buffers, rewrites the GPU slot tables and signals back. The
    /// expert matmuls read the tables through `waitBefore`, so they run after that signal.
    ///
    /// Safe to overwrite slots and tables in the job: the GPU has run everything before this
    /// layer's routing, including last token's use of this layer, and the matmuls that read
    /// them wait for the job.
    private func runAheadExperts(
        x: MLXArray, idx: MLXArray, indices: MLXArray, inverseOrder: MLXArray, doSort: Bool,
        isFused: Bool, table: ExpertSlotTable, e2s: MLXArray, s2e: MLXArray
    ) -> MLXArray {
        let event = _runAheadEvent ?? GPUEvent()
        _runAheadEvent = event
        let routedValue = _runAheadValue + 1
        let readyValue = _runAheadValue + 2
        _runAheadValue = readyValue
        let latest = _runAheadLatest
        latest.set(readyValue)
        // Read errors and a failed resolve go to this generation's latch, as on the
        // synchronous path. The job always signals, so the GPU never waits forever.
        let latch = SSDStreamingErrorLatch.active

        let routed = MLXFast.signalAfter(idx.asType(.uint32), event: event, value: routedValue)
        let e2sReady = MLXFast.waitBefore(e2s, after: routed, event: event, value: readyValue)
        let s2eReady = MLXFast.waitBefore(s2e, after: routed, event: event, value: readyValue)

        let count = idx.size
        SwitchGLU.runAheadQueue.async { [self] in
            // A built layer whose graph never runs (request cancelled mid-token) never
            // signals. Once a later token has rebuilt this layer nothing can wait on this
            // job, so drop it instead of holding up the queue.
            while !event.wait(routedValue, timeoutMS: 1000) {
                if latest.value > readyValue { return }
            }
            defer { event.signal(readyValue) }
            let work = {
                self.serviceRunAhead(
                    routed: routed, count: count, table: table, isFused: isFused,
                    e2s: e2s, s2e: s2e, latch: latch)
            }
            if let latch { SSDStreamingErrorLatch.withActive(latch, work) } else { work() }
        }

        let slotPerToken = MLX.take(e2sReady, routed.flattened(), axis: 0)
        var x = x
        let intermediate: MLXArray
        if isFused {
            let (xGate, xUp) = runFusedGateUpMatmul(
                x: x, gateProj: gateProj, slotPerToken: slotPerToken, slotExpertsMLX: s2eReady)
            intermediate = activated(xGate, xUp)
        } else {
            let xGate =
                gateIsUp
                ? nil
                : (gateProj as! QuantizedSwitchLinear).computeExpertsFused(
                    x, stackedBuffer: _stackedGate!, slotPerToken: slotPerToken,
                    slotExpertsMLX: s2eReady)
            let xUp = (upProj as! QuantizedSwitchLinear).computeExpertsFused(
                x, stackedBuffer: _stackedUp!, slotPerToken: slotPerToken, slotExpertsMLX: s2eReady)
            intermediate = activated(xGate ?? xUp, xUp)
        }
        x = (downProj as! QuantizedSwitchLinear).computeExpertsFused(
            intermediate, stackedBuffer: _stackedDown!, slotPerToken: slotPerToken,
            slotExpertsMLX: s2eReady)
        if doSort {
            return MLX.squeezed(scatterUnsort(x: x, invOrder: inverseOrder, shape: indices.shape), axis: -2)
        }
        return MLX.squeezed(x, axis: -2)
    }

    /// The CPU half of a run-ahead layer, on `runAheadQueue` once the routing is done.
    private func serviceRunAhead(
        routed: MLXArray, count: Int, table: ExpertSlotTable, isFused: Bool,
        e2s: MLXArray, s2e: MLXArray, latch: SSDStreamingErrorLatch?
    ) {
        let ids = routed.unsafeDataPointerWithoutEval!.assumingMemoryBound(to: UInt32.self)
        var experts = [Int]()
        var i = 0
        while i < count {
            let e = Int(ids[i])
            experts.append(e)
            while i < count && Int(ids[i]) == e { i += 1 }
        }
        guard let resolution = table.resolve(experts, reserved: []) else {
            let error = SSDStreamingError(underlyingError: NSError(
                domain: "SwitchGLU.runAhead", code: 1, userInfo: [
                    NSLocalizedDescriptionKey:
                        "\(experts.count) experts do not fit \(table.capacity) slots"]))
            (latch ?? SSDStreamingErrorLatch.shared).set(error)
            return
        }
        StreamEngine.shared.recordResolution(
            hits: experts.count - resolution.misses.count, misses: resolution.misses.count)
        if !resolution.misses.isEmpty {
            StreamEngine.shared.read(
                placementJobs(resolution.misses, isFused: isFused),
                units: resolution.misses.count, kind: .miss)
        }
        let e2sPtr = UnsafeMutableRawPointer(mutating: e2s.unsafeDataPointerWithoutEval!)
            .assumingMemoryBound(to: UInt32.self)
        let s2ePtr = UnsafeMutableRawPointer(mutating: s2e.unsafeDataPointerWithoutEval!)
            .assumingMemoryBound(to: UInt32.self)
        for (slot, expert) in table.occupant.enumerated() {
            s2ePtr[slot] = UInt32(expert ?? 0)
            if let expert { e2sPtr[expert] = UInt32(slot) }
        }
    }

    /// Claim slots for guessed experts and read them on a background queue.
    /// Safe to overwrite: the caller's routing readback already waited for every
    /// earlier GPU use of this layer's slots (they were last used by the previous token).
    /// Never evicts a slot another guess for this layer claimed, and claims at most half
    /// the slots in total so routing (top-8 of 16) always finds room.
    func prefetchAhead(_ experts: [Int]) {
        guard let table = _slotTable else { return }
        // Wrong guesses from the previous token that are still landing: skip, don't block.
        guard _stalePrefetches.allSatisfy({ $0.isFinished }) else { return }
        for stale in _stalePrefetches { table.release(stale.waitAll()) }
        _stalePrefetches = []
        let held = _pendingPrefetches.reduce(into: Set<Int>()) { $0.formUnion($1.slots) }
        let budget = table.capacity / 2 - held.count
        guard budget > 0 else { return }
        let targets = table.claim(experts, reserved: held, limit: budget)
        guard !targets.isEmpty else { return }
        let isFused = fusesGateUp
        let jobsPerExpert = targets.map { placementJobs([$0], isFused: isFused) }
        let pending = PendingPrefetch(targets)
        SwitchGLU.prefetchQueue.async {
            DispatchQueue.concurrentPerform(iterations: targets.count) { i in
                guard pending.begin(i) else { return }
                let err = StreamEngine.shared.read(jobsPerExpert[i], units: 1, kind: .prefetch)
                pending.finish(i, ok: err == nil)
            }
        }
        _pendingPrefetches.append(pending)
    }

    /// One expert's gate, up and down weight extents.
    private func makeExpertUnit(_ expert: Int) throws -> StreamableUnit {
        StreamableUnit(
            id: UnitID(layer: _streamLayer, expert: expert),
            extents: try [gateProj, upProj, downProj].map { try $0.ssdExtent(expertIndex: expert) })
    }

    /// Reads expert `expert`'s gate weight, unless the gate is the up projection (`gateIsUp`).
    private func readGateExpert(
        _ expert: Int, into dst: MLXArray, fallback: (path: String, tensorName: String)
    ) {
        guard !gateIsUp else { return }
        gateProj.readExpert(expert, into: dst, fallback: fallback)
    }

    /// Reads that place each expert's weights into its stacked slot, in gate, up,
    /// down order. Fused mode puts gate then up in one combined slot.
    private func placementJobs(_ placements: [(slot: Int, expert: Int)], isFused: Bool) -> [ReadJob] {
        let bpe = _stackedBytesPerExpert
        let downBpe = _stackedDownBytesPerExpert
        var jobs = [ReadJob]()
        jobs.reserveCapacity(placements.count * 3)
        for p in placements {
            let unit: StreamableUnit
            do {
                unit = try makeExpertUnit(p.expert)
            } catch {
                let streamingError = SSDStreamingError(underlyingError: error)
                SSDStreamingErrorLatch.active?.set(streamingError)
                SSDStreamingErrorLatch.shared.set(streamingError)
                continue
            }
            let (gate, up, down) = (unit.extents[0], unit.extents[1], unit.extents[2])
            if isFused {
                jobs.append(ReadJob(dst: _stackedGateUp!, dstOffset: p.slot * 2 * bpe, extent: gate))
                jobs.append(ReadJob(dst: _stackedGateUp!, dstOffset: p.slot * 2 * bpe + bpe, extent: up))
            } else {
                if !gateIsUp {
                    jobs.append(ReadJob(dst: _stackedGate!, dstOffset: p.slot * bpe, extent: gate))
                }
                jobs.append(ReadJob(dst: _stackedUp!, dstOffset: p.slot * bpe, extent: up))
            }
            jobs.append(ReadJob(dst: _stackedDown!, dstOffset: p.slot * downBpe, extent: down))
        }
        return jobs
    }

    /// Single fused `gatherQuantizedMM` over the combined `_stackedGateUp`
    /// buffer (shape `[CACHE_SLOTS, 2 * intermediate, hidden]`), then splits
    /// the output `[..., 2 * intermediate]` into `(xGate, xUp)` halves.
    ///
    /// Pre-conditions (guaranteed by `runStackedFastPath` cold init when
    /// `useFusedGateUp` is true):
    ///   - `_stackedGateUp` populated with gate -> first half, up -> second half per slot
    ///   - `_combinedGateUpScales` = `concat(gateProj.scales, upProj.scales, axis: 1)`
    ///   - `_combinedGateUpBiases` = `concat(gateProj.biases, upProj.biases, axis: 1)` (or nil)
    private func runFusedGateUpMatmul(
        x: MLXArray,
        gateProj: SwitchLinear,
        slotPerToken: MLXArray,
        slotExpertsMLX: MLXArray
    ) -> (MLXArray, MLXArray) {
        let qGate = gateProj as! QuantizedSwitchLinear
        // Gather the combined scales/biases for the experts currently in our slots.
        // _combinedGateUpScales is [numExperts, 2 * intermediate, hidden / groupSize].
        let stackedScales = MLX.take(_combinedGateUpScales!, slotExpertsMLX, axis: 0)
        var stackedBiases: MLXArray? = nil
        if let cb = _combinedGateUpBiases {
            stackedBiases = MLX.take(cb, slotExpertsMLX, axis: 0)
        }

        // ONE dispatch instead of two.
        // slotPerToken holds LRU cache-slot ids: grouped in runs but not ascending, so they must not
        // be declared sorted (mlx core 0.32 requires ascending ids for sortedIndices: true).
        let combined = MLX.gatherQuantizedMM(
            x, _stackedGateUp!,
            scales: stackedScales,
            biases: stackedBiases,
            rhsIndices: slotPerToken,
            transpose: true,
            groupSize: qGate.groupSize, bits: qGate.bits, mode: qGate.mode, sortedIndices: false
        )

        // Split [..., 2 * intermediate] into (xGate, xUp).
        let interDim = qGate.outputDims
        let leadingShape = Array(x.shape.dropLast())
        var combinedReshaped = combined
        let canonicalCombined = leadingShape + [2 * interDim]
        if combinedReshaped.shape != canonicalCombined {
            combinedReshaped = combinedReshaped.reshaped(canonicalCombined)
        }
        let xGate = combinedReshaped[.ellipsis, 0 ..< interDim]
        let xUp = combinedReshaped[.ellipsis, interDim ..< 2 * interDim]
        return (xGate, xUp)
    }

    public func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        // ── FP8 Memory-Resident Path ──
        // FP8 models are fully loaded in memory (35GB fits in 64GB UMA).
        // Bypass the SSD streaming / BATCH path completely, which is built for
        // QuantizedSwitchLinear and eager BF16 dequantization.
        let isFP8 = gateProj.weightScaleInv != nil && !ExpertStreamingConfig.shared.isEnabled
        if isFP8 {
            var xSorted = MLX.expandedDimensions(x, axes: [-2, -3])
            var idx = indices
            var inverseOrder = MLXArray()
            
            let doSort = indices.size >= 64
            if doSort {
                (xSorted, idx, inverseOrder) = gatherSort(x: xSorted, indices: indices)
            }
            
            let xGate = gateIsUp ? nil : gateProj(xSorted, idx, sortedIndices: doSort)
            let xUp = upProj(xSorted, idx, sortedIndices: doSort)
            let intermediate = activated(xGate ?? xUp, xUp)
            let result = downProj(intermediate, idx, sortedIndices: doSort)
            
            if doSort {
                let scattered = scatterUnsort(x: result, invOrder: inverseOrder, shape: indices.shape)
                return scattered.dim(-2) == 1 ? MLX.squeezed(scattered, axis: -2) : scattered
            }
            return result.dim(-2) == 1 ? MLX.squeezed(result, axis: -2) : result
        }

        // Stacked-buffer fused-matmul fast path (on unless MLX_MOE_STACKED=0).
        // Early-out into the stacked path when applicable; otherwise fall
        // through to the existing SSD-streaming / legacy code below.
        if SwitchGLU.useStackedBuffers,
           ExpertStreamingConfig.shared.isEnabled,
           let result = self.runStackedFastPath(x: x, indices: indices) {
            return result
        }

        var projected = projectExperts(x, indices)
        if let inverseOrder = projected.inverseOrder {
            projected.output = scatterUnsort(
                x: projected.output, invOrder: inverseOrder, shape: indices.shape)
        }
        return MLX.squeezed(projected.output, axis: -2)
    }

    /// Initializer for a custom expert activation (e.g. GELU-based experts).
    /// The default ``init(inputDims:hiddenDims:numExperts:bias:)`` hardcodes SiLU with a
    /// compiled fused gate/up kernel; this overload trades that fusion for flexibility.
    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        activation: @escaping (MLXArray) -> MLXArray,
        activationProduct: (@Sendable (MLXArray, MLXArray) -> MLXArray)? = nil,
        gateIsUp: Bool = false,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = activation
        self.activationProduct = activationProduct
        self.gateIsUp = gateIsUp

        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)

        super.init()
    }

    /// Transform the expanded input ahead of the expert gather/sort.
    ///
    /// This pair of hooks exists so subclasses can wrap the expert
    /// projections without copying the legacy path's dataflow — and
    /// silently detaching from future changes to it, e.g. the gather/sort
    /// threshold or the compiled activation product. `RotateSwitchGLU`
    /// rotates activations here; the identity defaults add no graph nodes.
    /// Not yet wired into the SSD-streaming / stacked-buffer fast paths above —
    /// only the legacy fallback path below calls these.
    func transformInput(_ x: MLXArray) -> MLXArray { x }

    /// Transform the activated hidden state ahead of `downProj`.
    /// Identity by default — see `transformInput`.
    func transformHidden(_ x: MLXArray) -> MLXArray { x }

    /// Decode has started: drop any prompt prefetch state and free the shared buffers.
    private func endPromptPipeline() {
        promptLookahead = nil
        promptPrefetch?.wait()
        promptPrefetch = nil
        PromptExpertPool.release()
    }

    /// Reads `experts` into `claim`'s buffers on a background queue, for this layer's next
    /// prompt chunk to wait on.
    fileprivate func startPromptPrefetch(_ claim: PromptExpertClaim, experts: Set<Int>) {
        guard let gateSSD = gateProj.resolveSSDInfo(), let upSSD = upProj.resolveSSDInfo(),
            let downSSD = downProj.resolveSSDInfo()
        else { return }
        let prefetch = PromptPrefetch(claim: claim, experts: experts)
        let ids = Array(experts)
        let set = claim.buffers
        prefetch.group.enter()
        Self.prefetchQueue.async {
            defer { prefetch.group.leave() }
            let readStart = DispatchTime.now().uptimeNanoseconds
            DispatchQueue.concurrentPerform(iterations: ids.count * 3) { i in
                prefetch.errors.catchError {
                    let e = ids[i / 3]
                    switch i % 3 {
                    case 0: self.readGateExpert(e, into: set.gate[e]!, fallback: gateSSD)
                    case 1: self.upProj.readExpert(e, into: set.up[e]!, fallback: upSSD)
                    default: self.downProj.readExpert(e, into: set.down[e]!, fallback: downSSD)
                    }
                }
            }
            StreamEngine.shared.recordPromptRead(
                bytes: ids.reduce(0) {
                    let gate = self.gateIsUp ? 0 : set.gate[$1]!.nbytes
                    return $0 + gate + set.up[$1]!.nbytes + set.down[$1]!.nbytes
                },
                nanos: DispatchTime.now().uptimeNanoseconds - readStart)
        }
        promptPrefetch = prefetch
    }

    /// Project and sort tokens through the three expert matmuls, returning the
    /// (still-sorted, still-unsqueezed) output alongside the inverse
    /// permutation needed to restore token order — the shared primitive both
    /// ``callAsFunction(_:_:)`` (unsort + squeeze) and ``callAndWeightedReduce``
    /// (fused weighted reduction, no unsort) build on.
    private func projectExperts(_ x: MLXArray, _ indices: MLXArray) -> (
        output: MLXArray, inverseOrder: MLXArray?
    ) {
        var x = MLX.expandedDimensions(x, axes: [-2, -3])
        x = transformInput(x)

        // We must force sorting/flattening when SSD streaming is active to properly batch
        // expert kernel dispatches dynamically over contiguous arrays.
        let isSSDStreaming = ExpertStreamingConfig.shared.isEnabled
        // NOTE: indices eval deferred to inside the cross-projection path below,
        // where it's merged with buffer allocation into fewer eval calls.
        let doSort = (indices.size >= 64) || isSSDStreaming

        var idx = indices
        var inverseOrder = MLXArray()

        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }

        // ── Cross-projection batched SSD streaming path ──────────────────
        // When all 3 projections are quantized and SSD-streaming is active,
        // orchestrate buffer allocation, pread, and compute across all 3
        // projections to minimize MLX.eval() calls:
        //   - Single-token (fast path): 1 eval merges idx + buffer alloc
        //   - Prompt (large batch): 2 evals (idx, then buffers)
        //   - NO final eval — next layer's eval(idx) forces this layer
        // This reduces from 4 evals/layer (original) to 1 eval/layer.
        if isSSDStreaming,
           let gateSSD = gateProj.resolveSSDInfo(),
           let upSSD = upProj.resolveSSDInfo(),
           let downSSD = downProj.resolveSSDInfo() {

            // ── EVAL REDUCTION STRATEGY ──────────────────────────────────────
            // For single-token generation (idx.size ≤ 32), we merge the sorted-
            // indices eval and buffer-allocation eval into ONE call, cutting from
            // 3 evals/layer to 1.  The final MLX.eval(x) is removed entirely:
            // the NEXT layer's SwitchGLU eval(idx) transitively forces this
            // layer's full output (including KV cache) through the lazy
            // dependency chain.  For the last layer, the generation loop's eval
            // of logits handles it.
            // ─────────────────────────────────────────────────────────────────

            if idx.size <= 32 {
                // ── FAST PATH: single-token generation with async I/O-GPU pipeline ──
                //
                // STRATEGY: Overlap NVMe I/O with GPU compute using asyncEval.
                //
                // Cold path (first token): Allocate persistent buffers, merged eval,
                //   full pread — same as ssd-opt-v1 baseline.
                //
                // Warm path (subsequent tokens): asyncEval(idx) starts GPU work
                //   (prev layer expert compute + current attention/router) while
                //   CPU speculatively preads predicted experts (from previous token's
                //   routing) into persistent buffers. After GPU sync, only ~30% of
                //   experts need on-demand pread (misses). Saves ~60ms/token by
                //   hiding I/O behind GPU compute.
                //
                // Memory cost: ~5GB for persistent buffers across 48 layers
                //   (vs ~13GB for the failed in-memory cache approach).

                // Buffers are sized on first use (usually top_k). A call that routes
                // more (e.g. an MTP verify step) must regrow them, or slot lookups
                // index past the end.
                endPromptPipeline()
                let plan = persistentBufferPlan(
                    allocated: _persistentGate?.count, needed: idx.size)
                if plan.regrow {
                    _persistentGate = nil
                    _persistentUp = nil
                    _persistentDown = nil
                    _previousExpertIds = nil
                }
                let maxBuffers = plan.capacity

                if _persistentGate == nil {
                    // ── COLD PATH: first token, allocate persistent buffers ──
                    _persistentGate = gateIsUp ? [] : gateProj.allocateExpertBuffers(maxBuffers)
                    _persistentUp = upProj.allocateExpertBuffers(maxBuffers)
                    _persistentDown = downProj.allocateExpertBuffers(maxBuffers)
                    if gateIsUp { _persistentGate = _persistentUp }


                    // Merged eval: idx + buffer allocations (same as ssd-opt-v1)
                    var toEval: [MLXArray] = [idx]
                    toEval.append(contentsOf: _persistentGate!)
                    toEval.append(contentsOf: _persistentUp!)
                    toEval.append(contentsOf: _persistentDown!)
                    MLX.eval(toEval)

                    // Handle empty indices
                    if idx.size == 0 {
                        var outShape = x.shape
                        outShape[outShape.count - 1] = downProj.outputDims
                        let result = MLXArray.zeros(outShape).asType(.float16)
                        if doSort {
                            return (result, inverseOrder)
                        }
                        return (result, nil)
                    }

                    // Parse routing
                    let cpuIndices = idx.asArray(UInt32.self)
                    var ranges = [ExpertRange]()
                    var startIdx = 0
                    while startIdx < cpuIndices.count {
                        let eid = Int(cpuIndices[startIdx])
                        var endIdx = startIdx + 1
                        while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                        ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                        startIdx = endIdx
                    }

                    // Full concurrent pread (baseline path)
                    let totalReads = ranges.count * 3
                    let errState = ThreadSafeError()
                    DispatchQueue.concurrentPerform(iterations: totalReads) { [ranges] i in
                        errState.catchError {
                        let expertIdx = i / 3
                        let projIdx = i % 3
                        let r = ranges[expertIdx]
                        switch projIdx {
                        case 0:
                            self.readGateExpert(r.id, into: self._persistentGate![expertIdx], fallback: gateSSD)
                        case 1:
                            self.upProj.readExpert(r.id, into: self._persistentUp![expertIdx], fallback: upSSD)
                        default:
                            self.downProj.readExpert(r.id, into: self._persistentDown![expertIdx], fallback: downSSD)
                        }
                        }
                    }
                    errState.check()

                    // Store routing for next token's predictions
                    _previousExpertIds = ranges.map { $0.id }

                    // Lazy compute
                    let usedGate = Array(_persistentGate![0..<ranges.count])
                    let usedUp = Array(_persistentUp![0..<ranges.count])
                    let usedDown = Array(_persistentDown![0..<ranges.count])
                    let xGate =
                        gateIsUp
                        ? nil : gateProj.computeExperts(x, buffers: usedGate, ranges: ranges)
                    let xUp = upProj.computeExperts(x, buffers: usedUp, ranges: ranges)
                    let intermediate = activated(xGate ?? xUp, xUp)
                    x = downProj.computeExperts(intermediate, buffers: usedDown, ranges: ranges)

                } else {
                    // ── WARM PATH: asyncEval + speculative pread pipeline ──

                    // Start GPU work asynchronously: forces prev layer's expert
                    // compute + current layer's attention + router.
                    // GPU time: ~2.7ms. CPU is free immediately.
                    asyncEval(idx)

                    // Speculative pread during GPU async window.
                    // Load previous token's experts into persistent buffers.
                    // ~70% will match this token's routing (expert stickiness).
                    // The 1.7ms of pread overlaps with 2.7ms of GPU work.
                    if let prevIds = _previousExpertIds {
                        let specCount = min(prevIds.count, maxBuffers)
                        let specReads = specCount * 3
                        let errState = ThreadSafeError()
                        DispatchQueue.concurrentPerform(iterations: specReads) { i in
                            errState.catchError {
                            let slot = i / 3
                            let proj = i % 3
                            let expertId = prevIds[slot]
                            switch proj {
                            case 0:
                                self.readGateExpert(expertId, into: self._persistentGate![slot], fallback: gateSSD)
                            case 1:
                                self.upProj.readExpert(expertId, into: self._persistentUp![slot], fallback: upSSD)
                            default:
                                self.downProj.readExpert(expertId, into: self._persistentDown![slot], fallback: downSSD)
                            }
                            }
                        }
                        errState.check()
                    }

                    // Sync on idx (blocks until GPU finishes attention + router)
                    if idx.size == 0 {
                        var outShape = x.shape
                        outShape[outShape.count - 1] = downProj.outputDims
                        let result = MLXArray.zeros(outShape).asType(.float16)
                        if doSort {
                            return (result, inverseOrder)
                        }
                        return (result, nil)
                    }

                    // Parse actual routing
                    let cpuIndices = idx.asArray(UInt32.self)
                    var ranges = [ExpertRange]()
                    var startIdx = 0
                    while startIdx < cpuIndices.count {
                        let eid = Int(cpuIndices[startIdx])
                        var endIdx = startIdx + 1
                        while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                        ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                        startIdx = endIdx
                    }
                    let actualIds = ranges.map { $0.id }

                    // Map actual experts to persistent buffer slots.
                    // Hits: buffer slot already has correct data from speculative pread.
                    // Misses: assign to a free slot, pread on demand.
                    var usedGate = [MLXArray]()
                    var usedUp = [MLXArray]()
                    var usedDown = [MLXArray]()

                    if let prevIds = _previousExpertIds {
                        var prevSlotMap = [Int: Int]()  // expertId -> buffer slot
                        for (slot, eid) in prevIds.enumerated() {
                            prevSlotMap[eid] = slot
                        }

                        var usedSlots = Set<Int>()
                        var missInfo = [(rangeIdx: Int, expertId: Int, bufferSlot: Int)]()
                        var slotExhausted = false

                        for (ri, r) in ranges.enumerated() {
                            if let slot = prevSlotMap[r.id], !usedSlots.contains(slot) {
                                // HIT: persistent buffer[slot] has correct expert data
                                usedGate.append(_persistentGate![slot])
                                usedUp.append(_persistentUp![slot])
                                usedDown.append(_persistentDown![slot])
                                usedSlots.insert(slot)
                            } else {
                                // MISS: find a free slot
                                guard let freeSlot = (0..<maxBuffers).first(where: { !usedSlots.contains($0) }) else {
                                    // All buffer slots exhausted — fall through to
                                    // full-pread path below (Issue #87)
                                    slotExhausted = true
                                    break
                                }
                                usedGate.append(_persistentGate![freeSlot])
                                usedUp.append(_persistentUp![freeSlot])
                                usedDown.append(_persistentDown![freeSlot])
                                usedSlots.insert(freeSlot)
                                missInfo.append((ri, r.id, freeSlot))
                            }
                        }

                        // Pread only misses (~30% of experts, ~6 reads at QD=6)
                        if !slotExhausted && !missInfo.isEmpty {
                            let totalMissReads = missInfo.count * 3
                            let errState = ThreadSafeError()
                            DispatchQueue.concurrentPerform(iterations: totalMissReads) { [missInfo] i in
                                errState.catchError {
                                let mIdx = i / 3
                                let proj = i % 3
                                let info = missInfo[mIdx]
                                switch proj {
                                case 0:
                                    self.readGateExpert(info.expertId, into: self._persistentGate![info.bufferSlot], fallback: gateSSD)
                                case 1:
                                    self.upProj.readExpert(info.expertId, into: self._persistentUp![info.bufferSlot], fallback: upSSD)
                                default:
                                    self.downProj.readExpert(info.expertId, into: self._persistentDown![info.bufferSlot], fallback: downSSD)
                                }
                                }
                            }
                            errState.check()
                        }
                    }

                    // Slot exhaustion or no predictions — full pread fallback
                    if usedGate.count != ranges.count {
                        usedGate.removeAll()
                        usedUp.removeAll()
                        usedDown.removeAll()
                        for i in 0..<ranges.count {
                            usedGate.append(_persistentGate![i])
                            usedUp.append(_persistentUp![i])
                            usedDown.append(_persistentDown![i])
                        }
                        let totalReads = ranges.count * 3
                        let errState = ThreadSafeError()
                        DispatchQueue.concurrentPerform(iterations: totalReads) { [ranges] i in
                            errState.catchError {
                            let expertIdx = i / 3
                            let projIdx = i % 3
                            let r = ranges[expertIdx]
                            switch projIdx {
                            case 0:
                                self.readGateExpert(r.id, into: self._persistentGate![expertIdx], fallback: gateSSD)
                            case 1:
                                self.upProj.readExpert(r.id, into: self._persistentUp![expertIdx], fallback: upSSD)
                            default:
                                self.downProj.readExpert(r.id, into: self._persistentDown![expertIdx], fallback: downSSD)
                            }
                            }
                        }
                        errState.check()
                    }

                    // Update routing for next token's predictions
                    _previousExpertIds = actualIds

                    // Lazy compute (no eval — next layer forces it)
                    let xGate =
                        gateIsUp
                        ? nil : gateProj.computeExperts(x, buffers: usedGate, ranges: ranges)
                    let xUp = upProj.computeExperts(x, buffers: usedUp, ranges: ranges)
                    let intermediate = activated(xGate ?? xUp, xUp)
                    x = downProj.computeExperts(intermediate, buffers: usedDown, ranges: ranges)
                }

            } else {
                // ── PROMPT PATH: larger batches ──
                // Eval indices first (needed for range count), then allocate exact buffers.
                let ahead = Self.promptPipeline ? promptLookahead : nil
                promptLookahead = nil
                MLX.eval([idx] + (ahead.map { [$0.predicted] } ?? []))

                // Handle empty indices
                if idx.size == 0 {
                    var outShape = x.shape
                    outShape[outShape.count - 1] = downProj.outputDims
                    let result = MLXArray.zeros(outShape).asType(.float16)
                    if doSort {
                        return (result, inverseOrder)
                    }
                    return (result, nil)
                }

                // Parse expert ranges
                let cpuIndices = idx.asArray(UInt32.self)
                var ranges = [ExpertRange]()
                var startIdx = 0
                while startIdx < cpuIndices.count {
                    let eid = Int(cpuIndices[startIdx])
                    var endIdx = startIdx + 1
                    while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                    ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                    startIdx = endIdx
                }

                // Experts the previous layer read ahead for this chunk, if its set is intact.
                let prefetch = promptPrefetch
                promptPrefetch = nil
                prefetch?.wait()
                let ready = prefetch.flatMap { $0.claim.isValid ? $0 : nil }
                let missing = ranges.indices.filter { ready?.experts.contains(ranges[$0].id) != true }

                // Allocate exact buffer count and eval
                let missGateOwn = gateIsUp ? [] : gateProj.allocateExpertBuffers(missing.count)
                let missUp = upProj.allocateExpertBuffers(missing.count)
                let missDown = downProj.allocateExpertBuffers(missing.count)
                let missGate = gateIsUp ? missUp : missGateOwn
                MLX.eval(missGateOwn + missUp + missDown)
                var gateBuffers = ranges.map { ready?.claim.buffers.gate[$0.id] ?? MLXArray() }
                var upBuffers = ranges.map { ready?.claim.buffers.up[$0.id] ?? MLXArray() }
                var downBuffers = ranges.map { ready?.claim.buffers.down[$0.id] ?? MLXArray() }
                for (m, r) in missing.enumerated() {
                    gateBuffers[r] = missGate[m]
                    upBuffers[r] = missUp[m]
                    downBuffers[r] = missDown[m]
                }

                // Concurrent pread (same as fast path)
                let totalReads = missing.count * 3
                let errState = ThreadSafeError()
                let readStart = DispatchTime.now().uptimeNanoseconds
                DispatchQueue.concurrentPerform(iterations: totalReads) { [ranges] i in
                    errState.catchError {
                    let m = i / 3
                    let r = ranges[missing[m]]
                    switch i % 3 {
                    case 0:
                        self.readGateExpert(r.id, into: missGate[m], fallback: gateSSD)
                    case 1:
                        self.upProj.readExpert(r.id, into: missUp[m], fallback: upSSD)
                    default:
                        self.downProj.readExpert(r.id, into: missDown[m], fallback: downSSD)
                    }
                    }
                }
                errState.check()
                StreamEngine.shared.recordPromptRead(
                    bytes: (missGateOwn + missUp + missDown).reduce(0) { $0 + $1.nbytes },
                    nanos: DispatchTime.now().uptimeNanoseconds - readStart)
                if PromptPrefetch.debug, let ready {
                    let used = Set(ranges.map(\.id))
                    print("[prompt-pipeline] used \(used.count) prefetched \(ready.experts.count) "
                        + "hit \(used.intersection(ready.experts).count) missed \(missing.count)")
                }

                // Start reading the next layer's predicted experts. Its buffers alternate
                // with this layer's, which the GPU finishes before the next layer routes.
                if let ahead {
                    let predicted = Set(ahead.predicted.asArray(Int32.self).map(Int.init))
                    ahead.target.startPromptPrefetch(
                        PromptExpertPool.claim(for: ahead.target, experts: predicted),
                        experts: predicted)
                }

                // Lazy compute (no eval — next layer forces it)
                let xGate =
                    gateIsUp ? nil : gateProj.computeExperts(x, buffers: gateBuffers, ranges: ranges)
                let xUp = upProj.computeExperts(x, buffers: upBuffers, ranges: ranges)
                let intermediate = activated(xGate ?? xUp, xUp)
                x = downProj.computeExperts(intermediate, buffers: downBuffers, ranges: ranges)
            }

            // Callers unsort with `inverseOrder`; unsorting here too scrambled the rows.
            return (x, doSort ? inverseOrder : nil)
        }

        // ── Fallback: original sequential path (non-SSD or non-quantized) ──
        let xUp = upProj(x, idx, sortedIndices: doSort)
        let xGate = gateIsUp ? xUp : gateProj(x, idx, sortedIndices: doSort)
        var hidden = activated(xGate, xUp)
        hidden = transformHidden(hidden)
        x = downProj(
            hidden,
            idx,
            sortedIndices: doSort)

        return (x, doSort ? inverseOrder : nil)
    }

    private func legacyWeightedReduction(
        _ projected: (output: MLXArray, inverseOrder: MLXArray?),
        indices: MLXArray,
        weights: MLXArray
    ) -> MLXArray {
        var output = projected.output
        if let inverseOrder = projected.inverseOrder {
            output = scatterUnsort(x: output, invOrder: inverseOrder, shape: indices.shape)
        }
        return weightedExpertSum(MLX.squeezed(output, axis: -2), weights)
    }

    /// Whether this call has the exact frozen, quantized inference topology
    /// supported by ``weightedExpertUnsort``.
    package func supportsDirectWeightedReduction(
        _ x: MLXArray, _ indices: MLXArray, weights: MLXArray
    ) -> Bool {
        let projections = [gateProj, upProj, downProj]
        return inputDims.isMultiple(of: 64)
            && x.ndim == 2
            && x.dim(1) == inputDims
            && x.dtype == .bfloat16
            && indices.ndim == 2
            && indices.dim(0) == x.dim(0)
            && indices.dim(1) == 8
            && indices.dtype == .uint32
            && weights.shape == indices.shape
            && weights.dtype == .bfloat16
            && indices.size >= 64
            && projections.allSatisfy {
                ObjectIdentifier(type(of: $0)) == ObjectIdentifier(QuantizedSwitchLinear.self)
                    && $0.bias == nil
            }
            && trainableParameters().flattened().isEmpty
    }

    /// Project and combine selected experts, directly reducing sorted
    /// production prefill rows when requested and eligible.
    ///
    /// Disabled, decode-sized, non-bfloat16, custom, and trainable calls use
    /// the established scatter + ``weightedExpertSum`` path unchanged.
    package func callAndWeightedReduce(
        _ x: MLXArray,
        _ indices: MLXArray,
        weights: MLXArray,
        fuseSortedReduction: Bool
    ) -> MLXArray {
        guard fuseSortedReduction,
            supportsDirectWeightedReduction(x, indices, weights: weights)
        else {
            return weightedExpertSum(callAsFunction(x, indices), weights)
        }

        let projected = projectExperts(x, indices)
        guard let inverseOrder = projected.inverseOrder,
            projected.output.ndim == 3,
            projected.output.dim(-2) == 1,
            projected.output.dim(-1) == inputDims,
            projected.output.dtype == .bfloat16
        else {
            return legacyWeightedReduction(projected, indices: indices, weights: weights)
        }

        return weightedExpertUnsort(
            sortedOutputs: MLX.squeezed(projected.output, axis: -2),
            inverseOrder: inverseOrder,
            weights: weights)
    }
}

// MARK: - FusedGateUpSwitchGLU

/// SwitchGLU variant for models that ship a single fused `gate_up_proj` weight
/// of shape `[numExperts, 2*hiddenDims, inputDims]` instead of separate
/// `gate_proj` / `up_proj`. Used by Gemma 4 26B MoE.
open class FusedGateUpSwitchGLU: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUpProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    let inputDims: Int
    let hiddenDims: Int
    let numExperts: Int
    let activation: (MLXArray) -> MLXArray
    let activationProduct: (@Sendable (MLXArray, MLXArray) -> MLXArray)?

    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = MLXNN.silu
        self.activationProduct = compiledSiluProduct

        self._gateUpProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: 2 * hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)

        super.init()
    }

    public init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        activation: @escaping (MLXArray) -> MLXArray,
        bias: Bool = false
    ) {
        self.inputDims = inputDims
        self.hiddenDims = hiddenDims
        self.numExperts = numExperts
        self.activation = activation
        self.activationProduct = nil

        self._gateUpProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: 2 * hiddenDims, numExperts: numExperts, bias: bias)
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: bias)

        super.init()
    }

    open func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var x = MLX.expandedDimensions(x, axes: [-2, -3])

        let doSort = indices.size >= 64

        var idx = indices
        var inverseOrder = MLXArray()

        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }

        let gateUp = gateUpProj(x, idx, sortedIndices: doSort)
        let parts = MLX.split(gateUp, parts: 2, axis: -1)
        let activated =
            if let activationProduct {
                activationProduct(parts[0], parts[1])
            } else {
                activation(parts[0]) * parts[1]
            }
        x = downProj(
            activated,
            idx,
            sortedIndices: doSort)

        if doSort {
            x = scatterUnsort(x: x, invOrder: inverseOrder, shape: indices.shape)
        }

        return MLX.squeezed(x, axis: -2)
    }
}

// MARK: - SwitchLinear

open class SwitchLinear: Module, Quantizable {
    @ModuleInfo(key: "weight") public var weight: MLXArray
    @ModuleInfo(key: "bias") public var bias: MLXArray?
    public var weightScaleInv: MLXArray?

    // SSD streaming map for unstacked experts: expertId -> (path, tensorName)
    public var unstackedSSDMap: [Int: (path: String, tensorName: String)]?
    public var tensorName: String?

    // resolveSSDInfo() runs per expert call on the decode path; building the URL there
    // made Foundation lstat the file every time (~4.7% of MiniMax's main thread).
    private let ssdPathLock = NSLock()
    private var ssdPathCache: (dir: URL, file: String, path: String)?

    public let inputDims: Int
    public let outputDims: Int
    public let numExperts: Int

    public func resolveSSDInfo() -> (path: String, tensorName: String)? {
        #if os(macOS)
        guard ExpertStreamingConfig.shared.useDirectNVMe else { return nil }
        if let map = unstackedSSDMap, let first = map[0] {
            return (first.path, first.tensorName)
        }
        guard let tName = self.tensorName,
              let filename = ExpertStreamerManager.shared?.getFile(for: tName),
              let dir = ExpertStreamingConfig.shared.modelDirectory else { return nil }
        ssdPathLock.lock()
        defer { ssdPathLock.unlock() }
        if let c = ssdPathCache, c.file == filename, c.dir == dir { return (c.path, tName) }
        let path = dir.appendingPathComponent(filename).path
        ssdPathCache = (dir, filename, path)
        return (path, tName)
        #else
        return nil
        #endif
    }

    public func resolveSSDInfo(expertIndex: Int) -> (path: String, tensorName: String, readIndex: UInt32)? {
        #if os(macOS)
        guard ExpertStreamingConfig.shared.useDirectNVMe else { return nil }
        if let unstacked = self.unstackedSSDMap?[expertIndex] {
            return (unstacked.path, unstacked.tensorName, 0)
        }
        guard let base = resolveSSDInfo() else { return nil }
        return (base.path, base.tensorName, UInt32(expertIndex))
        #else
        return nil
        #endif
    }

    /// Reads expert `expertIndex`'s weight into `dst`. A per-expert tensor is read by offset:
    /// the C reader caches by tensor name, so it reparsed a shard header per expert.
    public func readExpert(
        _ expertIndex: Int, into dst: MLXArray, fallback: (path: String, tensorName: String)
    ) {
        if unstackedSSDMap?[expertIndex] != nil,
            let extent = try? ssdExtent(expertIndex: expertIndex)
        {
            MLXFast.preadRangeInto(
                dst, dstOffset: 0, path: extent.path, fileOffset: extent.fileOffset,
                length: extent.length)
            return
        }
        let ssd =
            resolveSSDInfo(expertIndex: expertIndex)
            ?? (fallback.path, fallback.tensorName, UInt32(expertIndex))
        MLXFast.preadInto(
            dst, safetensorsPath: ssd.path, tensorName: ssd.tensorName,
            expertIndex: ssd.readIndex)
    }

    /// File extent of one expert's weight, with the same offsets `MLXFast.preadInto` uses.
    public func ssdExtent(expertIndex: Int) throws -> UnitExtent {
        guard let ssd = resolveSSDInfo(expertIndex: expertIndex) else {
            throw SafetensorsLayoutError(description: "no SSD source for expert \(expertIndex)")
        }
        let tensor = try SafetensorsLayout.shared.tensor(ssd.tensorName, in: ssd.path)
        // A per-expert (unstacked) tensor is the whole expert, not a stack to slice.
        if unstackedSSDMap?[expertIndex] != nil {
            return UnitExtent(path: ssd.path, fileOffset: tensor.dataStart, length: tensor.byteLength)
        }
        guard let extent = tensor.slab(Int(ssd.readIndex), path: ssd.path) else {
            throw SafetensorsLayoutError(
                description: "expert \(ssd.readIndex) out of range for \(ssd.tensorName)")
        }
        return extent
    }

    public init(inputDims: Int, outputDims: Int, numExperts: Int, bias: Bool = true) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts

        self._weight.wrappedValue = MLXArray.zeros([numExperts, outputDims, inputDims], type: Float16.self)

        if bias {
            self._bias.wrappedValue = MLXArray.zeros([numExperts, outputDims])
        }

        // weightScaleInv is a plain var (not @ModuleInfo), populated dynamically.
        // Expert weights are pre-dequanted in sanitize; no loader population needed.

        super.init()
    }

    /// Initializer meant for subclasses to provide weight and bias arrays directly.
    ///
    /// This is used e.g. by ``QuantizedSwitchLinear`` to provide quantized weights and biases
    /// rather than have ``SwitchLinear`` compute them.
    public init(
        inputDims: Int, outputDims: Int, numExperts: Int,
        weight: MLXArray, bias: MLXArray? = nil
    ) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts

        self._weight.wrappedValue = weight
        self._bias.wrappedValue = bias
    }

    private lazy var fp8GatherGemvKernel = {
        let metalSource = """
            uint base_row = threadgroup_position_in_grid.x * ROWS_PER_TG;
            uint token_idx = threadgroup_position_in_grid.y;
            uint ti_idx = thread_position_in_threadgroup.x;
            uint tg_size = threads_per_threadgroup.x;
            
            int expert_idx = indices[token_idx];
            if (expert_idx < 0 || expert_idx >= NUM_EXPERTS) {
                if (ti_idx == 0) {
                    for (uint r = 0; r < ROWS_PER_TG; r++) {
                        uint row = base_row + r;
                        if (row < OUT_DIM) out[token_idx * OUT_DIM + row] = (bfloat)0.0f;
                    }
                }
                return;
            }
            
            int scale_cols = (IN_DIM + BS - 1) / BS;
            int scale_expert_offset = expert_idx * ((OUT_DIM + BS - 1)/BS) * scale_cols;
            int w_expert_offset = expert_idx * OUT_DIM * IN_DIM;
            
            device const uint8_t *w_expert = (device const uint8_t *)w + w_expert_offset;
            device const bfloat *scales_expert = (device const bfloat *)scales + scale_expert_offset;
            device const bfloat *x_token = (device const bfloat *)x + token_idx * IN_DIM;
            
            for (uint r = 0; r < ROWS_PER_TG; r++) {
                uint row = base_row + r;
                if (row >= OUT_DIM) continue;
                
                float sum = 0.0f;
                for (int col = ti_idx; col < IN_DIM; col += tg_size) {
                    int scale_idx = (row / BS) * scale_cols + (col / BS);
                    float scale_val = (float)scales_expert[scale_idx];
                    
                    uint8_t w_byte = w_expert[row * IN_DIM + col];
                    
                    float w_val = 0.0f;
                    if (w_byte != 0 && w_byte != 0x80) {
                        uint s = (w_byte >> 7) & 1;
                        uint e = (w_byte >> 3) & 0xF;
                        uint m = w_byte & 0x7;
                        float sign = s ? -1.0f : 1.0f;
                        if (e == 0) {
                            w_val = sign * exp2(-6.0f) * (m / 8.0f);
                        } else if (!(e == 15 && m == 7)) {
                            w_val = sign * exp2(float(e) - 7.0f) * (1.0f + m / 8.0f);
                        }
                    }
                    
                    w_val *= scale_val;
                    float x_val = (float)x_token[col];
                    
                    sum += w_val * x_val;
                }
                
                threadgroup float shared_sum[1024];
                shared_sum[ti_idx] = sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                
                for (uint stride = tg_size / 2; stride > 0; stride /= 2) {
                    if (ti_idx < stride) {
                        shared_sum[ti_idx] += shared_sum[ti_idx + stride];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                
                if (ti_idx == 0) {
                    out[token_idx * OUT_DIM + row] = (bfloat)shared_sum[0];
                }
            }
        """
        return { (rowsPerTg: Int) in
            let actualSource = """
            #define IN_DIM \(self.inputDims)
            #define OUT_DIM \(self.outputDims)
            #define NUM_EXPERTS \(self.numExperts)
            #define BS 128
            #define ROWS_PER_TG \(rowsPerTg)
            
            \(metalSource)
            """
            return MLXFast.metalKernel(
                name: "fp8_gather_gemv",
                inputNames: ["x", "w", "scales", "indices"],
                outputNames: ["out"],
                source: actualSource
            )
        }
    }()

    open func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        let w = self.weight
        var result: MLXArray
        
        if let inv = self.weightScaleInv, inv.size > 0 {
            var numTokens = x.size / inputDims
            if numTokens == 0 {
                var outShape = x.shape
                outShape[outShape.count - 1] = outputDims
                return MLXArray.zeros(outShape).asType(x.dtype)
            }
            
            var x = x
            let expectedXShape = Array(indices.shape) + [inputDims]
            
            // If x doesn't match the expected broadcasting shape for indices, broadcast it
            // gatherMM natively broadcasts, but our fp8GatherGemvKernel does not.
            if x.shape != expectedXShape && x.size < indices.size * inputDims {
                var xToBroadcast = x
                if x.ndim == 5 {
                    // x is [B, S, 1, 1, D], we need [B, S, 1, D] to broadcast to [B, S, topK, D]
                    xToBroadcast = x.reshaped([x.dim(0), x.dim(1), 1, inputDims])
                }
                x = MLX.broadcast(xToBroadcast, to: expectedXShape)
            }
            
            numTokens = x.size / inputDims
            
            let xFlat = x.reshaped([numTokens, inputDims]).contiguous()
            let indicesFlat = indices.reshaped([numTokens]).contiguous()
            
            let outShape = [numTokens, outputDims]
            let safeInv = inv.asType(.bfloat16).contiguous()
            let wContig = w.contiguous()
            
            let isBatch = numTokens >= 64
            let rowsPerTg = isBatch ? 16 : 1
            let outDimGrid = (outputDims + rowsPerTg - 1) / rowsPerTg
            
            result = fp8GatherGemvKernel(rowsPerTg)(
                [xFlat, wContig, safeInv, indicesFlat],
                grid: (outDimGrid * 256, numTokens, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [outShape],
                outputDTypes: [x.dtype]
            )[0]
            result = result.reshaped(Array(x.shape.dropLast()) + [outputDims])
        } else {
            let weightT = w.swappedAxes(-1, -2)
            result = MLX.gatherMM(x, weightT, rhsIndices: indices, sortedIndices: sortedIndices)
        }

        if let bias = self.bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }

        return result
    }

    // MARK: - Cross-projection batching helpers (SSD streaming)

    /// Allocate zero-filled weight buffers for `count` experts (lazy, not yet eval'd).
    public func allocateExpertBuffers(_ count: Int) -> [MLXArray] {
        var buffers = [MLXArray]()
        for _ in 0..<count {
            buffers.append(MLXArray.zeros([1, self.outputDims, self.inputDims]).asType(self.weight.dtype))
        }
        return buffers
    }

    public func computeExperts(_ x: MLXArray, buffers: [MLXArray], ranges: [ExpertRange]) -> MLXArray {
        var expertResults = [MLXArray]()
        for (i, r) in ranges.enumerated() {
            let rangeX = x[r.start ..< r.end]
            let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
            
            var w = buffers[i]
            // DUMMY DEPENDENCY: Prevent MLX from caching fromFp8.
            // Since `buffers[i]` is mutated via C++ memcpy (preadInto), MLX doesn't know it changed.
            // We use a random value that evaluates to 0 (uint8) to force a new graph node.
            let dummy = MLXRandom.uniform(low: 0.0, high: 0.1).asType(.uint8)
            w = w + dummy

            if let inv = self.weightScaleInv, inv.size > 0 {
                // Swift MLX safetensors loader maps F8_E4M3 → uint8 (raw bit patterns).
                // We must call MLXFast.fromFp8 explicitly to get the same signed float values.
                let wFp = MLXFast.fromFp8(w, dtype: .bfloat16)
                // w is [1, outDim, inDim] (one expert loaded from SSD)
                let bs = 128
                let (m, n) = (wFp.dim(1), wFp.dim(2))
                let outBlocks = (m + bs - 1) / bs
                let inBlocks  = (n + bs - 1) / bs
                let padBottom = (bs - m % bs) % bs
                let padSide   = (bs - n % bs) % bs
                if i == 0 {

                }
                var padded = MLX.padded(wFp, widths: [IntOrPair((0, 0)), IntOrPair((0, padBottom)), IntOrPair((0, padSide))])
                if i == 0 {

                }
                padded = padded.reshaped([1, outBlocks, bs, inBlocks, bs])

                // inv may be:
                //  - 3D stacked: [numExperts, outBlocks, inBlocks]  (memory-resident path)
                //  - 2D per-expert: [outBlocks, inBlocks]           (if loaded directly)
                let invSlice: MLXArray
                if inv.ndim == 3 {
                    // Stacked: pick this expert's row and unsqueeze batch dim
                    invSlice = inv[r.id ..< r.id + 1]  // [1, outBlocks, inBlocks]
                    if i == 0 {

                    }
                } else {
                    // Already 2D — unsqueeze for batch broadcast
                    invSlice = MLX.expandedDimensions(inv, axis: 0)  // [1, outBlocks, inBlocks]
                    if i == 0 {

                    }
                }

                let scaled = padded * invSlice[0..., 0..., .newAxis, 0..., .newAxis]
                let dequantized = scaled.reshaped([1, m + padBottom, n + padSide])[0..., 0 ..< m, 0 ..< n]
                w = dequantized.asType(x.dtype)
            } else {
                if i == 0 { print("[SwitchLayers] computeExperts: NO weightScaleInv found! w shape=\(w.shape), dtype=\(w.dtype)") }
            }

            var expertOutput = MLX.gatherMM(
                rangeX, w.swappedAxes(-1, -2),
                rhsIndices: expertIndices,
                sortedIndices: true
            )
            if let bias = self.bias {
                let biasSlice = bias[r.id ..< r.id + 1]
                expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
            }
            let leadingShape = Array(rangeX.shape.dropLast())
            let canonicalShape = leadingShape + [self.outputDims]
            if expertOutput.shape != canonicalShape {
                expertOutput = expertOutput.reshaped(canonicalShape)
            }
            expertResults.append(expertOutput)
        }
        return MLX.concatenated(expertResults, axis: 0)
    }

    public func computeExpertsFused(
        _ x: MLXArray, stackedBuffer: MLXArray, slotPerToken: MLXArray, slotExperts: [Int32]
    ) -> MLXArray {
        // Fallback for unquantized/FP8 - emulate the fused gather by evaluating active slots sequentially
        let slots = slotPerToken.asArray(Int32.self)
        if slots.isEmpty {
            return MLXArray.zeros(x.shape).asType(x.dtype)
        }
        
        var currentSlot = slots.first ?? 0
        var currentStart = 0
        var ranges = [(slot: Int32, start: Int, end: Int)]()
        for (i, slot) in slots.enumerated() {
            if slot != currentSlot {
                ranges.append((slot: currentSlot, start: currentStart, end: i))
                currentSlot = slot
                currentStart = i
            }
        }
        ranges.append((slot: currentSlot, start: currentStart, end: slots.count))

        var expertResults = [MLXArray]()
        for r in ranges {
            let expertId = Int(slotExperts[Int(r.slot)])
            let rangeX = x[r.start ..< r.end]
            let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
            
            var w = stackedBuffer[Int(r.slot)][.newAxis, 0..., 0...] // [1, outDim, inDim]
            
            // CACHE BREAKER: Invalidate MLX graph cache for this buffer slot.
            // Since we mutate the underlying memory via pread (C++), we must change the ID.
            let dummy = MLXRandom.uniform(low: 0.0, high: 0.001)
            w = MLX.depends(input: w, dependencies: [dummy])
            
            if let inv = self.weightScaleInv, inv.size > 0 {
                let wFp = MLXFast.fromFp8(w, dtype: .bfloat16)
                
                MLX.eval(wFp)
                
                let bs = 128
                let (m, n) = (wFp.dim(1), wFp.dim(2))
                let padBottom = (bs - m % bs) % bs
                let padSide   = (bs - n % bs) % bs
                var padded = MLX.padded(wFp, widths: [IntOrPair((0, 0)), IntOrPair((0, padBottom)), IntOrPair((0, padSide))])
                padded = padded.reshaped([wFp.dim(0), (m + padBottom) / bs, bs, (n + padSide) / bs, bs])
                let invSlice = inv[expertId ..< expertId + 1]
                let scaled = padded * invSlice[0..., 0..., .newAxis, 0..., .newAxis]
                let dequantized = scaled.reshaped([wFp.dim(0), m + padBottom, n + padSide])[0..., 0 ..< m, 0 ..< n]
                w = dequantized.asType(x.dtype)
            } else {
                print("[SwitchLayers] computeExpertsFused: FATAL ERROR: NO weightScaleInv found! w shape=\(w.shape), dtype=\(w.dtype)")
                fflush(stdout)
            }
            
            var expertOutput = MLX.gatherMM(
                rangeX, w.swappedAxes(-1, -2),
                rhsIndices: expertIndices,
                sortedIndices: true
            )
            
            if let bias = self.bias {
                let biasSlice = bias[expertId ..< expertId + 1]
                expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
            }
            
            let leadingShape = Array(rangeX.shape.dropLast())
            let canonicalShape = leadingShape + [self.outputDims]
            if expertOutput.shape != canonicalShape {
                expertOutput = expertOutput.reshaped(canonicalShape)
            }
            expertResults.append(expertOutput)
        }
        
        return MLX.concatenated(expertResults, axis: 0)
    }

    public func toQuantized(groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode) -> Module {
        QuantizedSwitchLinear(self, groupSize: groupSize, bits: bits, mode: mode)
    }
}

open class QuantizedSwitchLinear: SwitchLinear, Quantized {
    @ModuleInfo(key: "scales") var scales: MLXArray
    @ModuleInfo(key: "biases") var biases: MLXArray?
    /// NVFP4 tensor scale per expert, `[numExperts]` float32; nil for other modes.
    @ParameterInfo(key: "global_scale") public var globalScale: MLXArray?

    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode
    public init(
        _ other: SwitchLinear, groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode = .affine
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode

        let (quantizedWeight, scales, biases) = MLX.quantized(
            other.weight, groupSize: groupSize, bits: bits, mode: mode)

        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases

        super.init(
            inputDims: other.inputDims, outputDims: other.outputDims, numExperts: other.numExperts,
            weight: quantizedWeight, bias: other.bias)

        self.freeze()
    }

    /// Gives the global scale a placeholder so `update(parameters:)` can load the checkpoint's.
    func expectGlobalScale() {
        if globalScale == nil {
            _globalScale.wrappedValue = MLXArray.zeros([numExperts], dtype: .float32)
            // Module caches its items; an empty module update rebuilds the cache.
            _ = try? update(modules: ModuleChildren(), verify: .none)
        }
    }

    override open func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        if ExpertStreamingConfig.shared.isEnabled {
            MLX.eval(indices)
            if indices.size == 0 {
                var outShape = x.shape
                outShape[outShape.count - 1] = self.outputDims
                return MLXArray.zeros(outShape).asType(.float16)
            }

            let cpuIndices = indices.asArray(UInt32.self)
            var expertResults = [MLXArray]()
            var startIdx = 0

            // macOS directNVMe: resolve the safetensors shard + tensor offset once.
            // iOS mmapPageCache: ssdInfo = nil → falls through to mmap prefault below.
            // Covers per-expert (unstacked) tensors too; iOS gets nil and uses the mmap fallback.
            let ssdInfo = self.resolveSSDInfo()

            // ---- Parse expert ranges ----
            var ranges = [ExpertRange]()
            while startIdx < cpuIndices.count {
                let eid = Int(cpuIndices[startIdx])
                var endIdx = startIdx + 1
                while endIdx < cpuIndices.count && Int(cpuIndices[endIdx]) == eid { endIdx += 1 }
                ranges.append(ExpertRange(id: eid, start: startIdx, end: endIdx))
                startIdx = endIdx
            }

            if let info = ssdInfo {
                // ---- Batch-allocate weight buffers (1 eval for all) ----
                var buffers = [MLXArray]()
                for _ in ranges {
                    buffers.append(MLXArray.zeros([1, self.weight.dim(1), self.weight.dim(2)]).asType(self.weight.dtype))
                }
                MLX.eval(buffers)

                // ---- Sequential pread into each fresh buffer ----
                for (i, r) in ranges.enumerated() {
                    readExpert(r.id, into: buffers[i], fallback: info)
                }

                // ---- GPU compute for all experts ----
                for (i, r) in ranges.enumerated() {
                    let rangeX = x[r.start ..< r.end]
                    let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
                    let expertScales = self.scales[r.id ..< r.id + 1]
                    var expertBiases: MLXArray? = nil
                    if let b = self.biases { expertBiases = b[r.id ..< r.id + 1] }

                    var expertOutput = MLX.gatherQuantizedMM(
                        rangeX, buffers[i],
                        scales: expertScales, biases: expertBiases,
                        rhsIndices: expertIndices, transpose: true,
                        groupSize: self.groupSize, bits: self.bits, mode: mode,
                        globalScale: globalScale?[r.id ..< r.id + 1], sortedIndices: true
                    )
                    if let bias = self.bias {
                        let biasSlice = bias[r.id ..< r.id + 1]
                        expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
                    }
                    let leadingShape = Array(rangeX.shape.dropLast())
                    let canonicalShape = leadingShape + [self.outputDims]
                    if expertOutput.shape != canonicalShape {
                        expertOutput = expertOutput.reshaped(canonicalShape)
                    }
                    expertResults.append(expertOutput)
                }
            } else {
                // iOS mmap fallback — original sequential path with per-expert eval
                for r in ranges {
                    let rangeX = x[r.start ..< r.end]
                    let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
                    let w = self.weight[r.id ..< r.id + 1]
                    MLX.eval(w)
                    MLXFast.prefault(w)
                    let expertScales = self.scales[r.id ..< r.id + 1]
                    var expertBiases: MLXArray? = nil
                    if let b = self.biases { expertBiases = b[r.id ..< r.id + 1] }
                    var expertOutput = MLX.gatherQuantizedMM(
                        rangeX, w,
                        scales: expertScales, biases: expertBiases,
                        rhsIndices: expertIndices, transpose: true,
                        groupSize: self.groupSize, bits: self.bits, mode: mode,
                        globalScale: globalScale?[r.id ..< r.id + 1], sortedIndices: true
                    )
                    if let bias = self.bias {
                        let biasSlice = bias[r.id ..< r.id + 1]
                        expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
                    }
                    let leadingShape = Array(rangeX.shape.dropLast())
                    let canonicalShape = leadingShape + [self.outputDims]
                    if expertOutput.shape != canonicalShape {
                        expertOutput = expertOutput.reshaped(canonicalShape)
                    }
                    MLX.eval(expertOutput)
                    expertResults.append(expertOutput)
                }
            }

            // Batch eval all expert outputs at once (directNVMe path)
            if let _ = ssdInfo, !expertResults.isEmpty {
                MLX.eval(expertResults)
            }

            if expertResults.isEmpty {
                var outShape = x.shape
                outShape[outShape.count - 1] = self.outputDims
                return MLXArray.zeros(outShape).asType(.float16)
            }
            // PAPPS Heuristic: Prefetch exactly these experts so they are in cache for the N+1 token.
            if let _ = ssdInfo {
                let uniqueIndices = Set(cpuIndices)
                for _ in uniqueIndices {
                    // MLXFast.pappsPrefetch(
                    //     safetensorsPath: info.path,
                    //     tensorName: info.tensorName,
                    //     expertIndex: idx
                    // )
                }
            }

            return MLX.concatenated(expertResults, axis: 0)
        }

        var result = MLX.gatherQuantizedMM(
            x,
            self.weight,
            scales: self.scales,
            biases: self.biases,
            rhsIndices: indices,
            transpose: true,
            groupSize: self.groupSize,
            bits: self.bits,
            mode: mode,
            globalScale: globalScale,
            sortedIndices: sortedIndices
        )

        if let bias = self.bias {
            result = result + MLX.expandedDimensions(bias[indices], axis: -2)
        }

        return result
    }


    /// Allocate zero-filled weight buffers for `count` experts (lazy, not yet eval'd).
    override public func allocateExpertBuffers(_ count: Int) -> [MLXArray] {
        var buffers = [MLXArray]()
        for _ in 0..<count {
            buffers.append(MLXArray.zeros([1, self.weight.dim(1), self.weight.dim(2)]).asType(self.weight.dtype))
        }
        return buffers
    }

    /// Load expert weights from SSD into pre-allocated (eval'd) buffers.
    public func loadExpertWeights(_ buffers: [MLXArray], ranges: [ExpertRange], ssdInfo: (path: String, tensorName: String)) {
        for (i, r) in ranges.enumerated() {
            readExpert(r.id, into: buffers[i], fallback: ssdInfo)
        }
    }

    /// Compute expert outputs using pre-loaded weight buffers. Returns LAZY result (no eval).
    override public func computeExperts(_ x: MLXArray, buffers: [MLXArray], ranges: [ExpertRange]) -> MLXArray {
        var expertResults = [MLXArray]()
        for (i, r) in ranges.enumerated() {
            let rangeX = x[r.start ..< r.end]
            let expertIndices = MLXArray.zeros([rangeX.dim(0)], type: UInt32.self)
            let expertScales = self.scales[r.id ..< r.id + 1]
            var expertBiases: MLXArray? = nil
            if let b = self.biases { expertBiases = b[r.id ..< r.id + 1] }

            var expertOutput = MLX.gatherQuantizedMM(
                rangeX, buffers[i],
                scales: expertScales, biases: expertBiases,
                rhsIndices: expertIndices, transpose: true,
                groupSize: self.groupSize, bits: self.bits, mode: mode,
                globalScale: globalScale?[r.id ..< r.id + 1], sortedIndices: true
            )
            if let bias = self.bias {
                let biasSlice = bias[r.id ..< r.id + 1]
                expertOutput = expertOutput + MLX.expandedDimensions(biasSlice[expertIndices], axis: -2)
            }
            let leadingShape = Array(rangeX.shape.dropLast())
            let canonicalShape = leadingShape + [self.outputDims]
            if expertOutput.shape != canonicalShape {
                expertOutput = expertOutput.reshaped(canonicalShape)
            }
            expertResults.append(expertOutput)
        }

        if expertResults.isEmpty {
            var outShape = x.shape
            outShape[outShape.count - 1] = self.outputDims
            return MLXArray.zeros(outShape).asType(.float16)
        }
        return MLX.concatenated(expertResults, axis: 0)
    }

    /// Stacked-buffer fused-matmul variant of `computeExperts`. Replaces the
    /// per-expert `gatherQuantizedMM` loop (one dispatch per expert) with a
    /// single dispatch over the full stacked weight buffer.
    ///
    /// - Parameters:
    ///   - x: input activations, shape `[totalTokens, ..., inputDims]`.
    ///   - stackedBuffer: weight buffer, shape `[CACHE_SLOTS, outputDims, inputDims]`.
    ///       Slots are populated externally via `MLXFast.preadIntoOffset`.
    ///   - slotPerToken: uint32 array mapping each token (along axis 0 of `x`)
    ///       to a slot index in `stackedBuffer`. Built from the routing.
    ///   - slotExperts: per-slot expert IDs (`0..<numExperts`). Used to gather
    ///       per-slot scales/biases from `self.scales` and `self.biases`.
    override public func computeExpertsFused(
        _ x: MLXArray,
        stackedBuffer: MLXArray,
        slotPerToken: MLXArray,
        slotExperts: [Int32]
    ) -> MLXArray {
        computeExpertsFused(
            x, stackedBuffer: stackedBuffer, slotPerToken: slotPerToken,
            slotExpertsMLX: MLXArray(slotExperts).asType(.uint32))
    }

    /// Same, with the slot -> expert map already on the GPU (`[N_slots]` uint32).
    public func computeExpertsFused(
        _ x: MLXArray,
        stackedBuffer: MLXArray,
        slotPerToken: MLXArray,
        slotExpertsMLX: MLXArray
    ) -> MLXArray {
        // Gather scales/biases for the experts currently in our slots.
        // Result shape: [N_slots, outputDims, inputDims / groupSize].
        let stackedScales = MLX.take(self.scales, slotExpertsMLX, axis: 0)
        var stackedBiases: MLXArray? = nil
        if let b = self.biases { stackedBiases = MLX.take(b, slotExpertsMLX, axis: 0) }

        // slotPerToken holds LRU cache-slot ids: grouped in runs but not ascending, so they must not
        // be declared sorted (mlx core 0.32 requires ascending ids for sortedIndices: true).
        var output = MLX.gatherQuantizedMM(
            x, stackedBuffer,
            scales: stackedScales,
            biases: stackedBiases,
            rhsIndices: slotPerToken,
            transpose: true,
            groupSize: self.groupSize, bits: self.bits, mode: mode,
            globalScale: globalScale.map { MLX.take($0, slotExpertsMLX, axis: 0) },
            sortedIndices: false
        )

        // Optional per-token bias add (gathered from per-slot bias).
        if let bias = self.bias {
            let stackedBias = MLX.take(bias, slotExpertsMLX, axis: 0)             // [N_slots, outputDims]
            let perTokenBias = MLX.take(stackedBias, slotPerToken, axis: 0)       // [tokens, outputDims]
            output = output + MLX.expandedDimensions(perTokenBias, axis: -2)
        }

        let leadingShape = Array(x.shape.dropLast())
        let canonicalShape = leadingShape + [self.outputDims]
        if output.shape != canonicalShape {
            output = output.reshaped(canonicalShape)
        }
        return output
    }
}

/// Expert buffers for one layer, used by the prompt pipeline. Allocated per expert as
/// predictions need them and kept across layers while the shapes match.
final class PromptExpertSet {
    private(set) var gate: [Int: MLXArray] = [:]
    private(set) var up: [Int: MLXArray] = [:]
    private(set) var down: [Int: MLXArray] = [:]
    /// Changes each time the set is handed to a layer, so older claims can tell.
    var stamp: UInt64 = 0

    /// Makes sure `experts` have buffers shaped for `layer`. A projection whose shape
    /// differs (Kimi K2.6 mixes down_proj bit widths between layers) starts over.
    func prepare(_ layer: SwitchGLU, experts: Set<Int>) {
        var fresh: [MLXArray] = []
        func fill(_ buffers: inout [Int: MLXArray], _ proj: SwitchLinear) {
            if let probe = proj.allocateExpertBuffers(1).first, let old = buffers.first?.value,
                old.shape != probe.shape || old.dtype != probe.dtype
            {
                buffers = [:]
            }
            let needed = experts.filter { buffers[$0] == nil }
            for (e, b) in zip(needed, proj.allocateExpertBuffers(needed.count)) {
                buffers[e] = b
                fresh.append(b)
            }
        }
        fill(&gate, layer.gateProj)
        fill(&up, layer.upProj)
        fill(&down, layer.downProj)
        if !fresh.isEmpty { MLX.eval(fresh) }
    }
}

/// A set handed to one layer; invalid once it is handed to another.
struct PromptExpertClaim {
    let buffers: PromptExpertSet
    let stamp: UInt64
    var isValid: Bool { buffers.stamp == stamp }
}

/// A background read of a layer's predicted experts for its next prompt chunk.
final class PromptPrefetch: @unchecked Sendable {
    /// `MLX_MOE_PROMPT_DEBUG=1` prints how well each layer's prediction covered it.
    static let debug = ProcessInfo.processInfo.environment["MLX_MOE_PROMPT_DEBUG"] == "1"

    let claim: PromptExpertClaim
    let experts: Set<Int>
    let group = DispatchGroup()
    let errors = ThreadSafeError()

    init(claim: PromptExpertClaim, experts: Set<Int>) {
        self.claim = claim
        self.experts = experts
    }

    /// Blocks until the read finishes, and reports its errors here.
    func wait() {
        group.wait()
        errors.check()
    }
}

/// Two alternating sets. Layer i's prefetch is read into one while layer i-1 computes from
/// the other; layer i+1's goes back to the first only after layer i has routed, which
/// waits for layer i-1's compute.
enum PromptExpertPool {
    nonisolated(unsafe) private static var sets: [PromptExpertSet] = []
    nonisolated(unsafe) private static var turn = 0
    nonisolated(unsafe) private static var stamp: UInt64 = 0

    static func claim(for layer: SwitchGLU, experts: Set<Int>) -> PromptExpertClaim {
        if sets.isEmpty { sets = [PromptExpertSet(), PromptExpertSet()] }
        let set = sets[turn]
        set.prepare(layer, experts: experts)
        turn ^= 1
        stamp += 1
        set.stamp = stamp
        return PromptExpertClaim(buffers: set, stamp: stamp)
    }

    static var isHoldingBuffers: Bool { !sets.isEmpty }

    /// Frees the sets (up to two layers of experts) once decode starts, and returns the
    /// memory to the OS file cache rather than keeping it in MLX's buffer cache.
    static func release() {
        if !sets.isEmpty {
            sets = []
            Memory.clearCache()
        }
    }
}

public class ExpertStreamerManager {
    nonisolated(unsafe) public static var shared: ExpertStreamerManager?

    public let weightMap: [String: String]

    public init(modelDirectory: URL) {
        var map = [String: String]()
        let indexUrl = modelDirectory.appendingPathComponent("model.safetensors.index.json")
        if let data = try? Data(contentsOf: indexUrl),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let weightMapJson = json["weight_map"] as? [String: String] {
            map = weightMapJson
        }
        self.weightMap = map
    }

    public func getFile(for tensorName: String) -> String? {
        return weightMap[tensorName]
    }
}

public final class SSDStreamMetrics: @unchecked Sendable {
    public static let shared = SSDStreamMetrics()
    private var totalBytes: Int = 0
    private var totalTimeNs: UInt64 = 0
    private var readCount: Int = 0
    private var lastLogTimeNs: UInt64 = DispatchTime.now().uptimeNanoseconds
    private let lock = NSLock()
    
    public func record(bytes: Int, timeNs: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        totalBytes += bytes
        totalTimeNs += timeNs
        readCount += 1
        
        let now = DispatchTime.now().uptimeNanoseconds
        if now - lastLogTimeNs >= 1_000_000_000 {
            let count = readCount
            _ = totalBytes
            _ = totalTimeNs
            
            self.readCount = 0
            self.totalBytes = 0
            self.totalTimeNs = 0
            self.lastLogTimeNs = now
            
            if count > 0 {
                // let mb = Double(bytes) / (1024.0 * 1024.0)
                // let avgMs = (Double(ns) / 1_000_000.0) / Double(count)
                // print(String(format: "[⚡️ SSD Stream] %.1f MB/s over %d chunks | Avg latency per chunk: %.6f ms", mb, count, avgMs))
                // fflush(stdout)
            }
        }
    }
}

/// A guess for the next MoE layer's experts, carried from one layer to the next.
public final class ExpertLookahead {
    public let predicted: MLXArray
    public let target: SwitchGLU

    public init(predicted: MLXArray, target: SwitchGLU) {
        self.predicted = predicted
        self.target = target
    }
}

/// Background reads for one layer's guessed experts, tracked per expert so routing
/// waits only for the guesses it needs.
final class PendingPrefetch: @unchecked Sendable {
    enum State { case queued, running, done, failed, cancelled }

    private let cond = NSCondition()
    private let targets: [(slot: Int, expert: Int)]
    private var state: [State]

    init(_ targets: [(slot: Int, expert: Int)]) {
        self.targets = targets
        self.state = Array(repeating: .queued, count: targets.count)
    }

    var slots: [Int] { targets.map(\.slot) }

    /// True when no read is queued or running.
    var isFinished: Bool {
        cond.lock()
        defer { cond.unlock() }
        return !state.contains { $0 == .queued || $0 == .running }
    }

    /// Called by the reader; false when the guess was cancelled before it started.
    func begin(_ i: Int) -> Bool {
        cond.lock()
        defer { cond.unlock() }
        guard state[i] == .queued else { return false }
        state[i] = .running
        return true
    }

    func finish(_ i: Int, ok: Bool) {
        cond.lock()
        state[i] = ok ? .done : .failed
        cond.broadcast()
        cond.unlock()
    }

    /// Cancel every guess that has not started and wait for the needed ones that are
    /// running. A needed guess still queued (behind farther-ahead reads) is cancelled too:
    /// its slot is released, so routing reads it now as a miss instead of waiting.
    /// Returns slots to release (cancelled or failed) and slots still being written.
    func settle(needed: Set<Int>) -> (release: [Int], inFlight: Set<Int>) {
        cond.lock()
        defer { cond.unlock() }
        for i in targets.indices where state[i] == .queued {
            state[i] = .cancelled
        }
        func pendingNeeded() -> Bool {
            targets.indices.contains { needed.contains(targets[$0].expert) && state[$0] == .running }
        }
        while pendingNeeded() { cond.wait() }
        var release: [Int] = []
        var inFlight = Set<Int>()
        for (i, t) in targets.enumerated() {
            switch state[i] {
            case .cancelled, .failed: release.append(t.slot)
            case .queued, .running: inFlight.insert(t.slot)
            case .done: break
            }
        }
        return (release, inFlight)
    }

    /// Wait for every read still running; returns slots whose read failed.
    func waitAll() -> [Int] {
        cond.lock()
        defer { cond.unlock() }
        while state.contains(where: { $0 == .queued || $0 == .running }) { cond.wait() }
        return targets.indices.filter { state[$0] == .failed }.map { targets[$0].slot }
    }
}


/// The newest run-ahead ready value of one layer, shared with its queued jobs.
final class RunAheadLatest: @unchecked Sendable {
    private let lock = NSLock()
    private var _value: UInt64 = 0
    var value: UInt64 { lock.withLock { _value } }
    func set(_ v: UInt64) { lock.withLock { _value = v } }
}
