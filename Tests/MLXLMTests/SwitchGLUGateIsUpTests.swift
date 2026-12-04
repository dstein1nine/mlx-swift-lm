// SharpAI fork tests: SwitchGLU with gateIsUp. Not part of upstream.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("SwitchGLU gateIsUp")
struct SwitchGLUGateIsUpTests {

    private func layer(gateIsUp: Bool, gate: MLXArray, up: MLXArray, down: MLXArray) -> SwitchGLU {
        let glu = SwitchGLU(
            inputDims: 8, hiddenDims: 16, numExperts: 4, activation: relu, gateIsUp: gateIsUp)
        glu.update(
            parameters: ModuleParameters.unflattened([
                "gate_proj.weight": gate, "up_proj.weight": up, "down_proj.weight": down,
            ]))
        return glu
    }

    /// relu(u) * u with the gate read from the up projection equals an explicit gate copy, and
    /// the flagged layer never touches its own gate weights (zeros here).
    @Test func residentOutputEqualsAnExplicitGateCopy() {
        MLXRandom.seed(7)
        let up = MLXRandom.normal([4, 16, 8])
        let down = MLXRandom.normal([4, 8, 16])
        let x = MLXRandom.normal([1, 3, 8])
        let indices = MLXArray([0, 2, 1, 3, 2, 0] as [Int32]).reshaped(1, 3, 2)
        let explicit = layer(gateIsUp: false, gate: up, up: up, down: down)(x, indices)
        let flagged = layer(gateIsUp: true, gate: MLXArray.zeros([4, 16, 8]), up: up, down: down)(
            x, indices)
        #expect(allClose(explicit, flagged).item(Bool.self))
        #expect(abs(explicit).max().item(Float.self) > 0)
    }
}
