"""Compare paired eval_harness --real-wav reports against UTF-8 references.

Match PREFIX*.REFERENCE.txt with the same stem's .BEFORE.json and .AFTER.json.
CER is a fraction. A negative cer_delta means fewer errors after the change.
"""
import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

if __package__:
    from .alignment_paths import count_changes, reference_states
else:
    from alignment_paths import count_changes, reference_states

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

from eval_harness import _norm_char_positions
from semantic import SPOKEN_FILLERS
from transcript_format import format_transcript


_REMOVE_FILLERS = str.maketrans("", "", SPOKEN_FILLERS)
_EVENT_FIELDS = ("draft_ms", "refresh_ms", "correction_ms", "last_revision_ms", "finalized_ms")


def _normalized(text: str, ignore_fillers: bool, normalize_numbers: bool = False) -> str:
    if normalize_numbers:
        # Apply the same display rules to all three inputs before stripping
        # punctuation. A date, a decimal point or a sign can be significant.
        text = format_transcript(text)
    words, _ = _norm_char_positions(text)
    return words.translate(_REMOVE_FILLERS) if ignore_fillers else words


def _updates(report, name, field, metric, option):
    rows = report.get(field)
    timing = report.get(metric)
    samples = report.get("samples")
    if (not isinstance(rows, list) or not isinstance(timing, dict)
            or type(timing.get("count")) is not int or timing["count"] != len(rows)
            or type(samples) is not int or samples <= 0):
        raise ValueError(f"{name}: missing or incomplete {field}, record with {option}")
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3
                or type(row[0]) is not int or type(row[1]) is not int
                or not 0 <= row[0] < row[1] <= samples
                or not isinstance(row[2], str) or not row[2]):
            raise ValueError(f"{name}: invalid {field} row")
    return rows


def _first_pass_text(report, name):
    """Score first corrections only when they form a non-overlapping timeline."""
    rows = _updates(report, name, "first_pass", "correction_ms", "--include-first-pass")
    end = 0
    parts = []
    for start, stop, text in sorted(rows):
        if start < end:
            raise ValueError(f"{name}: overlapping first corrections cannot be scored as one transcript")
        parts.append(text)
        end = stop
    return "".join(parts)


def _timed_updates(report, name, rows, field, stage):
    events = report.get("events")
    timings = events.get(field) if isinstance(events, dict) else None
    if not isinstance(timings, list) or len(timings) != len(rows):
        raise ValueError(f"{name}: missing {stage} times, record with --include-events")
    for (start, end, text), event in zip(rows, timings, strict=True):
        if (not isinstance(event, list) or len(event) != 2 or type(event[0]) is not int
                or event[0] != end or not _valid_ms(event[1])):
            raise ValueError(f"{name}: mismatched {stage} time")
        yield start, end, text, event[1]


def _draft_text(report, name, budget_ms=None):
    """Score one draft per cut, optionally taking timely first corrections.

    Each delay starts when the packet containing the span's end was sent.
    Earlier draft packets were necessarily sent no later than that packet.
    If a draft may still be in flight, refuse to substitute a future update.
    """
    updates = _updates(report, name, "draft_updates", "draft_ms", "--include-drafts")
    latest = {}
    for start, end, text in updates:
        if start in latest and end < latest[start][0]:
            raise ValueError(f"{name}: draft audio moved backwards")
        latest[start] = end, text
    high = 0
    for start, (end, _) in sorted(latest.items()):
        if start < high:
            raise ValueError(f"{name}: overlapping drafts")
        high = end
    if budget_ms is None:
        return "".join(latest[start][1] for start in sorted(latest))

    _first_pass_text(report, name)
    maximum = report["draft_ms"].get("max")
    if updates and (not _valid_ms(maximum) or maximum > budget_ms):
        raise ValueError(f"{name}: some drafts may arrive after the selected budget")
    # Older reports have no post-cut draft refresh. Newer ones can
    # contain one per cut, always timed from the same packet as Qwen.
    refreshed = {}
    if "refresh_ms" in report or "refresh_updates" in report:
        rows = _updates(report, name, "refresh_updates", "refresh_ms", "--include-drafts")
        for start, end, text, ms in _timed_updates(report, name, rows, "refresh_ms", "refresh"):
            if start in refreshed or start not in latest:
                raise ValueError(f"{name}: invalid draft refresh")
            refreshed[start] = end, text, ms

    selected = {}
    for start, end, text, ms in _timed_updates(report, name, report["first_pass"], "correction_ms", "correction"):
        until, draft = latest.pop(start, (start, ""))
        if until > end:
            raise ValueError(f"{name}: draft extends past its cut")
        if start in refreshed:
            stop, preview, wait = refreshed.pop(start)
            if stop != end or wait > ms:
                raise ValueError(f"{name}: refresh outside pending cut")
            if wait <= budget_ms:
                draft = preview
        selected[start] = text if ms <= budget_ms else draft
    if latest:
        raise ValueError(f"{name}: draft without a matching first correction")
    return "".join(selected[start] for start in sorted(selected))


def _read_report(path: Path, *, first_pass=False, drafts=False, budget_ms=None) -> dict:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path.name}: invalid JSON ({exc})") from exc
    if first_pass and isinstance(report, dict):
        report["rendered_text"] = _first_pass_text(report, path.name)
    elif (drafts or budget_ms is not None) and isinstance(report, dict):
        report["rendered_text"] = _draft_text(report, path.name, budget_ms)
    if not isinstance(report, dict) or not isinstance(report.get("rendered_text"), str):
        raise ValueError(f"{path.name}: expected a string rendered_text")
    if "wav_path" in report:
        if not isinstance(report["wav_path"], str):
            raise ValueError(f"{path.name}: expected a string wav_path")
        report["wav_path"] = Path(report["wav_path"]).name
    return report


def _alignment(reference: str, hypothesis: str) -> tuple[Counter, set[int], set[int]]:
    return _count_edits(Levenshtein.editops(reference, hypothesis))


def _count_edits(operations) -> tuple[Counter, set[int], set[int]]:
    counts = Counter()
    deleted, substituted = set(), set()
    for op in operations:
        counts[op.tag] += 1
        if op.tag == "delete":
            deleted.add(op.src_pos)
        elif op.tag == "replace":
            substituted.add(op.src_pos)
    return counts, deleted, substituted


def _deletion_bounds(reference: str, hypothesis: str, errors: int) -> dict[str, int]:
    """Find the fewest and most deletions among all minimum-edit alignments."""
    # For E edits and D deletions, optimize W*E + D and W*E - D. Since D
    # cannot exceed the reference length, an extra edit can never pay off.
    weight = len(reference) + 1
    cost = errors * weight
    least = Levenshtein.distance(reference, hypothesis, weights=(weight, weight + 1, weight))
    most = Levenshtein.distance(reference, hypothesis, weights=(weight, weight - 1, weight))
    return {"min": least - cost, "max": cost - most}


_STATES = ("correct", "deleted", "substituted")


def _reference_transitions(chars: int, old, new) -> dict[str, dict[str, int]]:
    """Rows are old outcomes, columns are new. Insertions have no reference position."""
    def state(alignment, index):
        _, missing, wrong = alignment
        if index in missing:
            return "deleted"
        return "substituted" if index in wrong else "correct"

    changed = old[1] | old[2] | new[1] | new[2]
    matrix = {row: dict.fromkeys(_STATES, 0) for row in _STATES}
    matrix["correct"]["correct"] = chars - len(changed)
    for index in changed:
        matrix[state(old, index)][state(new, index)] += 1
    return matrix


def _deletion_changes(matrix) -> dict[str, int]:
    return {
        "recovered": matrix["deleted"]["correct"],
        "still_missing": matrix["deleted"]["deleted"],
        "now_substituted": matrix["deleted"]["substituted"],
        "lost_correct": matrix["correct"]["deleted"],
        "lost_substitution": matrix["substituted"]["deleted"],
    }


def _deletion_agreement(reference, before, after, old, new) -> dict[str, int]:
    """Check which reference positions agree when the edit path is taken backwards.

    Repeated characters can yield the same number of recovered omissions
    but a different location. These two paths are a sensitivity check only.
    """
    def positions(alignment, *, reverse=False):
        _, missing, wrong = alignment
        if reverse:
            last = len(reference) - 1
            missing = {last - i for i in missing}
            wrong = {last - i for i in wrong}
        return missing, missing | wrong

    backward = reference[::-1]
    old_missing, old_errors = positions(old)
    new_missing, new_errors = positions(new)
    old_reverse, old_reverse_errors = positions(_alignment(backward, before[::-1]), reverse=True)
    new_reverse, new_reverse_errors = positions(_alignment(backward, after[::-1]), reverse=True)
    return {
        "recovered": len((old_missing - new_errors) & (old_reverse - new_reverse_errors)),
        "lost_correct": len((new_missing - old_errors) & (new_reverse - old_reverse_errors)),
    }


def _summary(chars: int, before: Counter, after: Counter) -> dict:
    def metrics(counts):
        return {
            "substitutions": counts["replace"], "deletions": counts["delete"],
            "insertions": counts["insert"], "character_errors": counts.total(),
            "cer": counts.total() / chars,
        }

    return {
        "reference_chars": chars, "before": metrics(before), "after": metrics(after),
        "cer_delta": (after.total() - before.total()) / chars,
    }


def _score_range(start, end, old, new):
    transitions = _reference_transitions(end - start, old, new)
    return {
        **_summary(end - start, old[0], new[0]),
        "reference_transitions": transitions,
        "deletion_changes": _deletion_changes(transitions),
    }


def _split_scores(cut, length, old_edits, new_edits, states):
    """Partition the global path. Do not reset the recognizer or realign a substring."""
    # Insertions precede src_pos. An insertion at the split belongs to
    # the suffix. A trailing insertion still belongs to the last part.
    sections = []
    for start, end in ((0, cut), (cut, length)):
        def restrict(operations):
            return _count_edits(op for op in operations if start <= min(op.src_pos, length - 1) < end)

        row = _score_range(start, end, restrict(old_edits), restrict(new_edits))
        row.update(start=start, end=end)
        if states:
            row["invariant_changes"] = count_changes(*(s[start:end] for s in states))
        sections.append(row)
    return sections


def _valid_ms(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _live_timings(report: dict) -> dict:
    """Extract numeric timings without forwarding transcripts or session data."""

    timings = {k: report[k] for k in ("startup_ms", "first_draft_ms", "save_ms") if _valid_ms(report.get(k))}
    for field in (*_EVENT_FIELDS, "send_lag_ms"):
        stats = report.get(field)
        if not isinstance(stats, dict) or type(stats.get("count")) is not int or stats["count"] <= 0:
            continue
        keys = ("count", "mean", "median", "p95", "p99")
        if all(_valid_ms(stats.get(key)) for key in keys):
            timings[field] = {key: stats[key] for key in keys}
            if _valid_ms(stats.get("max")):
                timings[field]["max"] = stats["max"]
    return timings


def _paired_events(before: dict, after: dict, field: str) -> dict:
    """Compare only unambiguous updates ending at the same PCM sample."""
    def by_sample(report):
        rows = report["events"].get(field)
        if not isinstance(rows, list) or len(rows) != report[field]["count"]:
            raise ValueError(f"Invalid {field} event count")
        delays = {}
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
                    or not 0 < row[0] <= report["samples"] or not _valid_ms(row[1])):
                raise ValueError(f"Invalid {field} event")
            end, delay = row
            delays[end] = delay if end not in delays else None
        return {end: value for end, value in delays.items() if value is not None}

    old, new = by_sample(before), by_sample(after)
    changes = [new[t] - old[t] for t in old.keys() & new.keys()]
    return {
        "matched": len(changes),
        "unmatched_before": before[field]["count"] - len(changes),
        "unmatched_after": after[field]["count"] - len(changes),
        "faster": sum(d < 0 for d in changes),
        "slower": sum(d > 0 for d in changes),
        "median_delta_ms": round(statistics.median(changes), 3) if changes else None,
    }


def _replay_comparison(before: dict, after: dict) -> dict:
    comparison = {"same_text": before["rendered_text"] == after["rendered_text"]}
    for field in ("draft", "visible_drafts", "first_corrections"):
        key = field + "_sha256"
        if before.get(key) and after.get(key):
            comparison["same_" + field] = before[key] == after[key]
    times = before.get("replay_sec"), after.get("replay_sec")
    if all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times):
        comparison["replay_sec"] = {"before": times[0], "after": times[1]}
    # Report the two distributions for each clip separately. Averaging
    # percentiles across clips would not give the pooled percentile.
    old_live, new_live = _live_timings(before), _live_timings(after)
    if old_live and new_live:
        comparison["live"] = {"before": old_live, "after": new_live}
        if all(isinstance(r.get("events"), dict) and r.get("pcm_sha256")
               and type(r.get("samples")) is int for r in (before, after)):
            comparison["live"]["paired"] = {
                key: _paired_events(before, after, key)
                for key in _EVENT_FIELDS if key in old_live and key in new_live
            }
    return comparison


def compare(
    directory: Path, prefix: str, before: str, after: str, reference: str,
    *, ignore_fillers: bool = False, deletion_bounds: bool = False,
    normalize_numbers: bool = False, first_pass: bool = False, split_at: int | None = None,
    drafts: bool = False, budget_ms: int | None = None,
) -> dict:
    if sum((first_pass, drafts, budget_ms is not None)) > 1:
        raise ValueError("Select only one of --first-pass, --drafts, --budget-ms")
    if budget_ms is not None and (type(budget_ms) is not int or budget_ms < 0):
        raise ValueError("--budget-ms requires a nonnegative integer")
    if before == after:
        raise ValueError("before and after must be different report labels")
    suffixes = (f".{reference}.txt", f".{before}.json", f".{after}.json")
    stems = {
        path.name.removesuffix(suffix)
        for path in directory.iterdir() if path.name.startswith(prefix) and path.is_file()
        for suffix in suffixes if path.name.endswith(suffix)
    }
    if not stems:
        raise ValueError(f"No matching files for prefix {prefix!r} in {directory}")

    if split_at is not None and len(stems) != 1:
        raise ValueError("--split-at requires exactly one recording")

    clips = []
    chars, old_total, new_total = 0, Counter(), Counter()
    for stem in sorted(stems):
        ref_path, old_path, new_path = (directory / (stem + suffix) for suffix in suffixes)
        ref = _normalized(ref_path.read_text(encoding="utf-8"), ignore_fillers, normalize_numbers)
        if not ref:
            raise ValueError(f"{ref_path.name}: empty reference after normalization")
        if split_at is not None and (type(split_at) is not int or not 0 < split_at < len(ref)):
            raise ValueError(f"--split-at must be inside the normalized reference ({len(ref)} characters)")
        options = dict(first_pass=first_pass, drafts=drafts, budget_ms=budget_ms)
        old = _read_report(old_path, **options)
        new = _read_report(new_path, **options)
        if budget_ms is not None:
            cuts = [sorted((a, b) for a, b, _ in report["first_pass"]) for report in (old, new)]
            if cuts[0] != cuts[1]:
                raise ValueError(f"{stem}: --budget-ms requires matching audio cuts")
        for key in ("wav_path", "start_sec", "duration_sec", "samples", "pcm_sha256"):
            if key in old and key in new and old[key] != new[key]:
                raise ValueError(f"{stem}: mismatched {key}")
        old_text = _normalized(old["rendered_text"], ignore_fillers, normalize_numbers)
        new_text = _normalized(new["rendered_text"], ignore_fillers, normalize_numbers)
        old_edits = Levenshtein.editops(ref, old_text)
        new_edits = Levenshtein.editops(ref, new_text)
        old_alignment = _count_edits(old_edits)
        new_alignment = _count_edits(new_edits)
        clip = {"id": stem, **_score_range(0, len(ref), old_alignment, new_alignment),
                **_replay_comparison(old, new)}
        if budget_ms is not None:
            clip["on_time"] = {
                "cuts": len(old["first_pass"]),
                "before": sum(t <= budget_ms for _, t in old["events"]["correction_ms"]),
                "after": sum(t <= budget_ms for _, t in new["events"]["correction_ms"]),
            }
        states = None
        if deletion_bounds:
            clip["deletion_bounds"] = {
                "before": _deletion_bounds(ref, old_text, old_alignment[0].total()),
                "after": _deletion_bounds(ref, new_text, new_alignment[0].total()),
            }
            clip["deletion_agreement"] = _deletion_agreement(
                ref, old_text, new_text, old_alignment, new_alignment,
            )
            states = reference_states(ref, old_text), reference_states(ref, new_text)
            clip["invariant_changes"] = count_changes(*states)
        if split_at is not None:
            clip["sections"] = _split_scores(split_at, len(ref), old_edits, new_edits, states)
        clips.append(clip)
        chars += len(ref)
        old_total.update(old_alignment[0])
        new_total.update(new_alignment[0])

    total = _summary(chars, old_total, new_total)
    total["clip_outcomes"] = {}
    for metric in ("character_errors", "deletions"):
        deltas = [c["after"][metric] - c["before"][metric] for c in clips]
        total["clip_outcomes"][metric] = {
            "improved": sum(d < 0 for d in deltas), "unchanged": deltas.count(0),
            "worsened": sum(d > 0 for d in deltas),
        }
    total["reference_transitions"] = {
        row: {col: sum(c["reference_transitions"][row][col] for c in clips) for col in _STATES}
        for row in _STATES
    }
    total["deletion_changes"] = _deletion_changes(total["reference_transitions"])
    if deletion_bounds:
        total["deletion_bounds"] = {
            side: {k: sum(c["deletion_bounds"][side][k] for c in clips) for k in ("min", "max")}
            for side in ("before", "after")
        }
        total["deletion_agreement"] = {
            key: sum(c["deletion_agreement"][key] for c in clips)
            for key in ("recovered", "lost_correct")
        }
        total["invariant_changes"] = {
            key: sum(c["invariant_changes"][key] for c in clips)
            for key in clips[0]["invariant_changes"]
        }
    total["same_text"] = all(c["same_text"] for c in clips)
    for key in ("same_draft", "same_visible_drafts", "same_first_corrections"):
        if all(key in c for c in clips):
            total[key] = all(c[key] for c in clips)
    if all("replay_sec" in c for c in clips):
        total["replay_sec"] = {
            side: round(sum(c["replay_sec"][side] for c in clips), 4)
            for side in ("before", "after")
        }
    result = {
        "prefix": prefix, "before": before, "after": after, "reference": reference,
        "clips": clips, "total": total,
    }
    if ignore_fillers:
        result["ignored_characters"] = SPOKEN_FILLERS
    if normalize_numbers:
        result["normalize_numbers"] = True
    if drafts:
        result["drafts"] = True
    if budget_ms is not None:
        result["budget_ms"] = budget_ms
        total["on_time"] = {k: sum(c["on_time"][k] for c in clips) for k in ("cuts", "before", "after")}
    if first_pass:
        result["first_pass"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--split-at", type=int, metavar="N",
                        help="Also report the first N normalized reference characters and the rest "
                             "of one recording, retaining the full alignment")
    parser.add_argument("--drafts", action="store_true",
                        help="Score the last streaming draft of each span before post-cut refreshes")
    parser.add_argument("--budget-ms", type=int, metavar="MS",
                        help="Use the first correction or latest draft available within MS after each cut")
    parser.add_argument("--first-pass", action="store_true",
                        help="Score first visible corrections instead of the final saved text")
    parser.add_argument(
        "--ignore-fillers", action="store_true",
        help=f"Recompute alignment after dropping {SPOKEN_FILLERS} from both references and transcripts",
    )
    parser.add_argument(
        "--normalize-numbers", action="store_true",
        help="Apply the server's number formatting equally to the reference and both transcripts",
    )
    parser.add_argument(
        "--deletion-bounds", action="store_true",
        help="Report bounds, reverse alignment and positions certain on every optimal path (slower)",
    )
    args = parser.parse_args(argv)
    try:
        result = compare(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
