// From ios/ run
// swiftc -O ClassroomASR/Core/*.swift TestSupport/Benchmark.swift -o /tmp/asr-benchmark && /tmp/asr-benchmark
// The measurements exclude model inference, network traffic and UIKit layout.
import Foundation

@main
enum Benchmark {
    static func main() throws {
        let text = Array(repeating: Unicode.Scalar("课"), count: 50_000) + [Unicode.Scalar("程")]
        let op = EditOp(start: 0, end: 10_001, old_text: String(repeating: "课", count: 10_000) + "程",
                        new_text: "改", left_context: "", right_context: "")
        measure("Rebase a long edit in repeated text") {
            guard let range = DiffEngine.resolveRange(for: op, in: text) else {
                preconditionFailure("missing edit")
            }
            precondition(range == 40_000..<50_001)
            return range.lowerBound
        }

        let patches = (1...1_000).map {
            [DocSegment(id: "d", text: "下节课将会讨论第\($0)个问题", state: .draft)]
        }
        for count in [100, 1_000, 5_000] {
            let segments = (0..<count).map {
                DocSegment(id: "s\($0)", text: "今天第\($0)节课，我们讨论一个重要的知识点。😀", state: .finalized)
            }
            let draft = DocSegment(id: "d", text: "下节课", state: .draft)
            measure("1,000 draft updates after \(count) segments") {
                var doc = TranscriptBuffer()
                doc.applySnapshot(docVersion: 0, segments: segments + [draft])
                var checksum = 0
                for (i, patch) in patches.enumerated() {
                    let old = doc
                    doc.applyPatch(baseVersion: i, docVersion: i + 1, replaceFrom: count,
                                   deleteCount: 1, segments: patch)
                    precondition(doc != old && doc.hasDraftText && !doc.isEmpty)
                    let result = doc.textPatch(after: old)
                    checksum += result.keepUTF16 + (result.insertedRuns.first?.text.utf8.count ?? 0)
                }
                return checksum + doc.text.utf8.count
            }
        }

        try measure("Buffer and acknowledge 64 MiB of PCM") {
            let fifo = PCMBacklog()
            let block = Data(repeating: 23, count: 1 << 20)
            for _ in 0..<64 { try fifo.append(block) }
            var sum = 0
            for _ in 0..<2_048 {
                let bytes = try fifo.peek(128)
                sum += Int(bytes[0])
                fifo.ackUpTo(samples: fifo.baseSampleOffset + 16_384)
            }
            precondition(fifo.count == 0)
            return sum
        }
    }

    private static func measure(_ name: String, _ body: () throws -> Int) rethrows {
        var times = [Double]()
        var checksum = 0
        for _ in 0..<5 {
            let start = DispatchTime.now().uptimeNanoseconds
            checksum += try body()
            times.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
        }
        let median = String(format: "%.3f", times.sorted()[2])
        print("\(name)  \(median) ms median  checksum \(checksum)")
    }
}
