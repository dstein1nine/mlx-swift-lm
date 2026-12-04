// SharpAI fork tests: Ergo tool calls. Not part of upstream.
//
// Ergo's chat template writes each call as compact JSON between <ctrl3> and <ctrl4>.

import Foundation
import Testing

@testable import MLXLMCommon

@Suite("Ergo tool calls")
struct SharpAIErgoToolCallTests {

    static let weather: [String: any Sendable] = [
        "type": "function",
        "function": [
            "name": "get_weather",
            "parameters": [
                "type": "object", "properties": ["city": ["type": "string"]],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]

    @Test func inferredFromModelType() {
        #expect(ToolCallFormat.infer(from: "ergo") == .ergo)
    }

    /// Text the full model produced (2026-12-04), streamed in small pieces.
    @Test func streamedCallsAreParsedAndTheMarkersRemoved() throws {
        let output =
            #"I'll look up the weather.<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>"#
            + #"<ctrl3>{"name":"get_weather","arguments":{"city":"Rome"}}<ctrl4>"#
        let processor = ToolCallProcessor(format: .ergo, tools: [Self.weather])
        var content = ""
        var index = output.startIndex
        while index < output.endIndex {
            let next =
                output.index(index, offsetBy: 5, limitedBy: output.endIndex) ?? output.endIndex
            content += processor.processChunk(String(output[index ..< next])) ?? ""
            index = next
        }
        processor.processEOS()
        #expect(content == "I'll look up the weather.")
        try #require(processor.toolCalls.count == 2)
        #expect(processor.toolCalls[0].function.name == "get_weather")
        #expect(processor.toolCalls[0].function.arguments["city"] == .string("Paris"))
        #expect(processor.toolCalls[1].function.arguments["city"] == .string("Rome"))
    }
}
