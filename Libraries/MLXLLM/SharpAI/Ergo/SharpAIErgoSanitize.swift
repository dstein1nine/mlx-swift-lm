// SharpAI fork overlay: ergo checkpoint key remapping. Not part of upstream mlx-swift-lm.
//
// The module tree keeps the checkpoint's own names, so most keys only gain the `model.` prefix.
// Names, dtypes and shapes were read from the Ergo-mxfp4 shard headers (2026-12-03):
//   - `tok_embeddings` -> `model.embed_tokens`, `norm` -> `model.norm`, `output` -> `lm_head`,
//     stored in float32 because the reference's lm_head matmul is float32 (+4.3 GB);
//   - `feed_forward.gate_kernel` [hidden, experts] is transposed into a Linear weight;
//   - `feed_forward.{up,down}_proj` (stacked experts) move under `switch_mlp`. MXFP4 bytes are
//     viewed as uint32 words (no value changes) and `<proj>_scale` becomes `.scales`. The up
//     arrays also fill `gate_proj` (same arrays, no copy): SwitchGLU with relu then computes
//     relu(u) * u = relu²(u);
//   - `shared_{up,down}_proj` are stored [in, out] (transformers' conversion mapping transposes
//     them too) and become Linear weights [out, in].
// Layers at or past `num_hidden_layers` are dropped, so truncated checkpoints load. Keys already
// in module form (`model.…`, `lm_head.…`) pass through, so the mapping is idempotent.

import Foundation
import MLX

public enum SharpAIErgoSanitizer {

    /// Maps a checkpoint onto this model's module keys. See the file header.
    public static func remapCheckpoint(
        _ weights: [String: MLXArray], configuration: SharpAIErgoConfiguration
    ) -> [String: MLXArray] {
        var out = [String: MLXArray]()
        out.reserveCapacity(weights.count)
        for (key, value) in weights {
            switch key {
            case "tok_embeddings.weight": out["model.embed_tokens.weight"] = value
            case "norm.weight": out["model.norm.weight"] = value
            case "output.weight": out["lm_head.weight"] = value.asType(.float32)
            case _ where key.hasPrefix("model.") || key.hasPrefix("lm_head."):
                // Already module keys (an MLX re-save): keep them.
                if let layer = layerIndex(String(key.dropFirst("model.".count))),
                    layer >= configuration.hiddenLayers
                {
                    continue
                }
                out[key] = key == "lm_head.weight" ? value.asType(.float32) : value
            default:
                if let layer = layerIndex(key), layer >= configuration.hiddenLayers { continue }
                let (name, mapped) = feedForwardKey(
                    key, value, mxfp4: configuration.hasMXFP4Experts)
                out["model." + name] = mapped
                if name.contains(".switch_mlp.up_proj.") {
                    let gate = name.replacingOccurrences(of: ".up_proj.", with: ".gate_proj.")
                    out["model." + gate] = mapped
                }
            }
        }
        return out
    }

    /// Layer index for `layers.<n>.…` keys, nil otherwise.
    static func layerIndex(_ key: String) -> Int? {
        guard key.hasPrefix("layers.") else { return nil }
        return Int(key.dropFirst("layers.".count).prefix { $0 != "." })
    }

    /// Renames and reshapes the `feed_forward.` tensors that are not already module keys.
    private static func feedForwardKey(_ key: String, _ value: MLXArray, mxfp4: Bool)
        -> (String, MLXArray)
    {
        guard let range = key.range(of: ".feed_forward.") else { return (key, value) }
        let owner = String(key[..<range.upperBound])
        switch key[range.upperBound...] {
        case "gate_kernel":
            return (owner + "gate_kernel.weight", value.transposed())
        case "up_proj", "down_proj":
            let proj = String(key[range.upperBound...])
            return (owner + "switch_mlp.\(proj).weight", mxfp4 ? packedWords(value) : value)
        case "up_proj_scale", "down_proj_scale":
            let proj = key[range.upperBound...].dropLast("_scale".count)
            return (owner + "switch_mlp.\(proj).scales", value.asType(.uint8))
        case "shared_up_proj", "shared_down_proj":
            return (key + ".weight", value.transposed())
        default:
            return (key, value)
        }
    }

    /// MXFP4 bytes as the uint32 words MLX's mxfp4 layers read (same bytes, little-endian).
    private static func packedWords(_ value: MLXArray) -> MLXArray {
        guard value.dtype == .uint8 || value.dtype == .int8, value.dim(-1) % 4 == 0 else {
            return value
        }
        return value.asType(.uint8).view(dtype: .uint32)
    }
}
