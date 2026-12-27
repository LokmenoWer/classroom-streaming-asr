import Foundation

/// Minimal Unicode-scalar diff engine. All start/end indices are 0-based
/// Unicode scalar (code point) offsets, matching Python native str indexing.
enum DiffEngine {
    static let contextScalars = 16
    private static let minAnchorLength = 4

    static func diff(original: String, edited: String) -> [EditOp] {
        if original.utf8.elementsEqual(edited.utf8) { return [] }
        let oldScalars = Array(original.unicodeScalars)
        let newScalars = Array(edited.unicodeScalars)

        var rawRanges: [(oldRange: Range<Int>, newRange: Range<Int>)] = []
        collectDiffs(old: oldScalars, oldRange: 0..<oldScalars.count,
                     new: newScalars, newRange: 0..<newScalars.count,
                     out: &rawRanges)

        return rawRanges.compactMap { pair in
            if pair.oldRange.isEmpty && pair.newRange.isEmpty { return nil }
            let start = pair.oldRange.lowerBound
            let end = pair.oldRange.upperBound
            let leftStart = max(0, start - contextScalars)
            let rightEnd = min(oldScalars.count, end + contextScalars)
            return EditOp(
                start: start,
                end: end,
                old_text: string(from: oldScalars, range: pair.oldRange),
                new_text: string(from: newScalars, range: pair.newRange),
                left_context: string(from: oldScalars, range: leftStart..<start),
                right_context: string(from: oldScalars, range: end..<rightEnd)
            )
        }
    }

    private static func collectDiffs(old: [Unicode.Scalar], oldRange: Range<Int>,
                                     new: [Unicode.Scalar], newRange: Range<Int>,
                                     out: inout [(oldRange: Range<Int>, newRange: Range<Int>)]) {
        var oStart = oldRange.lowerBound
        var oEnd = oldRange.upperBound
        var nStart = newRange.lowerBound
        var nEnd = newRange.upperBound

        while oStart < oEnd && nStart < nEnd && old[oStart] == new[nStart] {
            oStart += 1
            nStart += 1
        }
        while oEnd > oStart && nEnd > nStart && old[oEnd - 1] == new[nEnd - 1] {
            oEnd -= 1
            nEnd -= 1
        }

        if oStart == oEnd && nStart == nEnd { return }
        if oStart == oEnd || nStart == nEnd {
            out.append((oStart..<oEnd, nStart..<nEnd))
            return
        }

        if let anchor = longestCommonAnchor(old: old, oldRange: oStart..<oEnd,
                                            new: new, newRange: nStart..<nEnd,
                                            minLength: minAnchorLength) {
            collectDiffs(old: old, oldRange: oStart..<anchor.oldStart,
                         new: new, newRange: nStart..<anchor.newStart,
                         out: &out)
            collectDiffs(old: old, oldRange: (anchor.oldStart + anchor.length)..<oEnd,
                         new: new, newRange: (anchor.newStart + anchor.length)..<nEnd,
                         out: &out)
        } else {
            out.append((oStart..<oEnd, nStart..<nEnd))
        }
    }

    private struct Anchor {
        let oldStart: Int
        let newStart: Int
        let length: Int
    }

    private static func longestCommonAnchor(old: [Unicode.Scalar], oldRange: Range<Int>,
                                            new: [Unicode.Scalar], newRange: Range<Int>,
                                            minLength: Int) -> Anchor? {
        guard oldRange.count >= minLength && newRange.count >= minLength else { return nil }

        // Index k-grams in the shorter side for O(N) anchor discovery.
        let k = minLength
        let indexOld = oldRange.count <= newRange.count
        let ref = indexOld ? old : new
        let refRange = indexOld ? oldRange : newRange
        let scan = indexOld ? new : old
        let scanRange = indexOld ? newRange : oldRange

        var positions: [[Unicode.Scalar]: [Int]] = [:]
        let maxRefStart = refRange.upperBound - k
        for i in refRange.lowerBound...maxRefStart {
            let key = Array(ref[i..<(i + k)])
            if (positions[key]?.count ?? 0) < 8 {
                positions[key, default: []].append(i)
            }
        }

        var best: Anchor?
        let maxScanStart = scanRange.upperBound - k
        var j = scanRange.lowerBound
        while j <= maxScanStart {
            let key = Array(scan[j..<(j + k)])
            guard let candidates = positions[key] else {
                j += 1
                continue
            }
            var bestAtJ = 0
            for i in candidates {
                // Skip if extending backwards matches (we'll evaluate from the true run start).
                if i > refRange.lowerBound && j > scanRange.lowerBound && ref[i - 1] == scan[j - 1] {
                    continue
                }
                var len = k
                while i + len < refRange.upperBound &&
                        j + len < scanRange.upperBound &&
                        ref[i + len] == scan[j + len] {
                    len += 1
                }
                if len > (best?.length ?? (minLength - 1)) {
                    if indexOld {
                        best = Anchor(oldStart: i, newStart: j, length: len)
                    } else {
                        best = Anchor(oldStart: j, newStart: i, length: len)
                    }
                }
                if len > bestAtJ { bestAtJ = len }
            }
            j += max(1, bestAtJ / 2)
        }
        return best
    }

    /// Keep local previews anchored to the same words across ASR revisions.
    /// A repeated digit at the old offset alone is not evidence of a match.
    static func resolveRange(for op: EditOp, in scalars: [Unicode.Scalar]) -> Range<Int>? {
        let target = Array(op.old_text.unicodeScalars)
        let left = Array(op.left_context.unicodeScalars)
        let right = Array(op.right_context.unicodeScalars)
        if op.start >= left.count, op.end >= op.start, op.end <= scalars.count - right.count,
           op.end - op.start == target.count,
           scalars[op.start..<op.end].elementsEqual(target),
           scalars[(op.start - left.count)..<op.start].elementsEqual(left),
           scalars[op.end..<(op.end + right.count)].elementsEqual(right) {
            return op.start..<op.end
        }

        if target.isEmpty {
            // An insertion needs one unambiguous boundary.
            let boundaries = findAll(left + right, in: scalars)
            guard boundaries.count == 1 else { return nil }
            let start = boundaries[0] + left.count
            return start..<start
        }

        let matches = findAll(target, in: scalars)
        if left.isEmpty && right.isEmpty {
            guard matches.count == 1 else { return nil }
            return matches[0]..<(matches[0] + target.count)
        }

        // If the ASR changed part of the context, require a unique best overlap.
        // Leave an ambiguous edit pending for the server's version-aware merge.
        var best: Range<Int>?
        var bestScore = 0
        for start in matches {
            let end = start + target.count
            var before = 0
            var after = 0
            while before < min(left.count, start),
                  scalars[start - before - 1] == left[left.count - before - 1] {
                before += 1
            }
            while after < min(right.count, scalars.count - end),
                  scalars[end + after] == right[after] {
                after += 1
            }
            let score = before + after
            if score > bestScore {
                bestScore = score
                best = start..<end
            } else if score == bestScore {
                best = nil
            }
        }
        return best
    }

    static func apply(ops: [EditOp], to text: String) -> String {
        var scalars = Array(text.unicodeScalars)
        var resolved: [(Range<Int>, [Unicode.Scalar])] = []
        resolved.reserveCapacity(ops.count)
        for op in ops {
            if let range = resolveRange(for: op, in: scalars) {
                resolved.append((range, Array(op.new_text.unicodeScalars)))
            }
        }
        resolved.sort { $0.0.lowerBound > $1.0.lowerBound }
        var lastLower = Int.max
        for (range, replacement) in resolved where range.upperBound <= lastLower {
            scalars.replaceSubrange(range, with: replacement)
            lastLower = range.lowerBound
        }
        return String(String.UnicodeScalarView(scalars))
    }

    /// KMP keeps lookup linear even for repeated text and preserves overlapping matches.
    private static func findAll(_ needle: [Unicode.Scalar], in haystack: [Unicode.Scalar]) -> [Int] {
        guard !needle.isEmpty, needle.count <= haystack.count else { return [] }
        var prefix = Array(repeating: 0, count: needle.count)
        var matched = 0
        for i in 1..<needle.count {
            while matched > 0 && needle[matched] != needle[i] {
                matched = prefix[matched - 1]
            }
            if needle[matched] == needle[i] { matched += 1 }
            prefix[i] = matched
        }

        var result: [Int] = []
        matched = 0
        for i in haystack.indices {
            while matched > 0 && needle[matched] != haystack[i] {
                matched = prefix[matched - 1]
            }
            if needle[matched] == haystack[i] { matched += 1 }
            if matched == needle.count {
                result.append(i + 1 - matched)
                matched = prefix[matched - 1]
            }
        }
        return result
    }

    private static func string(from scalars: [Unicode.Scalar], range: Range<Int>) -> String {
        String(String.UnicodeScalarView(scalars[range]))
    }
}
