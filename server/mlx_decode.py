"""Verify short runs of streaming draft tokens with Qwen's causal decoder.

The draft never enters the ASR prompt. Prefer a longer word only when the
model scores it close to its first choice and the draft agrees locally.
After a mismatch, discard all keys and values conditioned on a rejected prefix.
For a close alternative, check the original sound at two playback rates.
"""
import logging
import re
from importlib.metadata import PackageNotFoundError, version

if __package__:
    from .audio import SAMPLE_RATE
    from .acoustic_timeline import fill_gaps, may_need_confirmation, _PROTECTED, _HAN
    from .mlx_crops import confirm_clause
    from .acoustic_disputes import resolve_dispute
    from .acoustic_onset import restore_onset
    from .acoustic_questions import restore_question
    from .mlx_gap import verify_gap
    from .mlx_phrases import verify_phrase
    from .mlx_rescore import confirm_one
    from .mlx_vocab import top_two as _top_two
    from .mlx_window import AudioWindow, _cache_prefix, letters as _letters, resample
    from .semantic import (SPOKEN_FILLERS, _ANY_NUMERAL_RE, _NEGATION_RISK_RE,
                           normalize_words_with_offsets)
else:
    from audio import SAMPLE_RATE
    from acoustic_timeline import fill_gaps, may_need_confirmation, _PROTECTED, _HAN
    from mlx_crops import confirm_clause
    from acoustic_disputes import resolve_dispute
    from acoustic_onset import restore_onset
    from acoustic_questions import restore_question
    from mlx_gap import verify_gap
    from mlx_phrases import verify_phrase
    from mlx_rescore import confirm_one
    from mlx_vocab import top_two as _top_two
    from mlx_window import AudioWindow, _cache_prefix, letters as _letters, resample
    from semantic import (SPOKEN_FILLERS, _ANY_NUMERAL_RE, _NEGATION_RISK_RE,
                          normalize_words_with_offsets)

_MAX_MARGIN = 1.5
_BOUNDARY_MARGIN = .625


def supported(model) -> bool:
    # This adapter relies on the cache layout of the pinned MLX package.
    if type(model).__module__ != "qwen3_asr_mlx.model":
        return False
    try:
        return version("qwen3-asr-mlx") == "0.3.0"
    except PackageNotFoundError:
        return False


def _match_end(draft: str, prefix: str) -> int:
    """Find the end of a unique occurrence of a suffix Qwen has accepted."""
    for size in range(min(10, len(prefix)), 1, -1):
        tail = prefix[-size:]
        index = draft.find(tail)
        if index < 0:
            continue
        return 0 if draft.find(tail, index + 1) >= 0 else index + size
    return 0


def _continuation(draft: str, prefix: str, *, peaks=()) -> str:
    start = _match_end(draft, prefix)
    if not start:
        return ""
    # Streaming drafts can repeat the last syllable at a chunk edge.
    # This only changes the proposal. Qwen can still emit the repeat.
    if draft[start:start + 1] == prefix[-1]:
        start += 1
    if peaks:
        # Multiple low-confidence peaks can mark a collision, weak speech
        # or a wrong anchor. Let the normal streaming draft propose instead.
        weak = [i for i, p in enumerate(peaks[start:start + 10])
                if not (-.8 <= p.logp <= 0 and p.margin >= .5)]
        if len(weak) >= 3:
            return ""
    return draft[start:start + 24]


def _boundary_continuation(source: str, positions: list[int], words: str, emitted: str) -> str:
    """Match through punctuation, but keep separators in the proposed continuation."""
    end = _match_end(words, "".join(c for c in emitted if c.isalnum()))
    if not end:
        return ""
    start = positions[end - 1] + 1
    if not emitted[-1].isalnum():
        while start < len(source) and not source[start].isalnum():
            start += 1
    return source[start:start + 30]


def _proposals(tokenizer, draft: str, prefix: str, *, opening: bool) -> list[int]:
    """Use only one strongly anchored term while the first phrase forms."""
    guesses = tokenizer.encode(_continuation(draft, prefix))
    if not opening:
        return guesses
    if not guesses or len(prefix) < 4:
        return []
    term = tokenizer.decode(guesses[:1])
    if len(term) < 3 or prefix[-4:] + term not in draft:
        return []
    return guesses[:1]


def _prefer_full_word(
    draft: str, prefix: str, winner: str, proposal: str, following: str, margin: float,
) -> bool:
    """Rescore a Chinese token extension, never an arbitrary substitution."""
    if not winner or not proposal.startswith(winner) or len(prefix) < 2:
        return False
    suffix = proposal[len(winner):]
    if len(suffix) != 1 or not 0 <= margin <= _MAX_MARGIN:
        return False
    if not re.fullmatch(r"[\u4e00-\u9fff]+", proposal):
        return False
    anchor = prefix[-2:] + proposal
    pos = draft.find(anchor)
    if pos < 0 or pos != draft.rfind(anchor):
        return False
    if (_ANY_NUMERAL_RE.search(suffix) or _NEGATION_RISK_RE.search(proposal)
            or "几" in suffix or suffix.endswith("儿")):
        return False
    if following and (following.startswith(suffix) or following[0].isdigit()):
        return False
    # Inserting a classifier can change a quantity, unit or date. Only
    # allow colloquial 一点 when both decoders follow it with a particle.
    if _ANY_NUMERAL_RE.search(winner):
        particles = ("吧", "嘛", "啊", "呀", "呢", "儿")
        if (proposal != "一点" or _ANY_NUMERAL_RE.search(prefix[-1:])
                or not following.startswith(particles)
                or not draft.startswith(particles, pos + len(anchor))):
            return False
    elif not following or not following[0].isalnum() or not draft.startswith(following[0], pos + len(anchor)):
        return False
    # Include both sides for multi-character negations and operators.
    before = prefix[-3:] + winner + following[:3]
    after = prefix[-3:] + proposal + following[:3]
    return (
        _NEGATION_RISK_RE.findall(before) == _NEGATION_RISK_RE.findall(after)
        and _ANY_NUMERAL_RE.findall(before) == _ANY_NUMERAL_RE.findall(after)
        and not (suffix.startswith("点") and _ANY_NUMERAL_RE.match(following))
    )


def _generate(step, propose, trim, eos, max_tokens: int, prefer=None, *, window: int = 4) -> list[int]:
    """step consumes the last accepted token plus zero or more proposals."""
    if max_tokens <= 0:
        return []
    initial, _ = step([])
    tokens = [initial[0]]
    while len(tokens) < max_tokens and tokens[-1] not in eos:
        budget = min(window, max_tokens - len(tokens) - 1)
        guesses = propose(tokens)[:budget] if budget else []
        predicted, margins = step([tokens[-1], *guesses])
        if len(predicted) != len(guesses) + 1:
            raise ValueError("Expected one prediction for each decoder input")
        for i, token in enumerate(predicted):
            if (prefer and i < len(guesses) and token not in eos and token != guesses[i]
                    and margins[i] <= _MAX_MARGIN
                    and prefer(tokens, token, guesses[i], predicted[i + 1], margins[i])):
                token = guesses[i]
            tokens.append(token)
            if token in eos or i == len(guesses) or token != guesses[i]:
                if i < len(guesses):
                    trim(len(guesses) - i)
                break
    return tokens


class _BoundaryVerifier:
    """Recompute close decisions from the last tokenwise prefix.

    Even retained rows of an earlier batch can differ slightly from
    one-token evaluation. Never use such a cache to settle a near tie.
    """

    def __init__(self, fork, advance, eos):
        self._eos = eos
        self._fork = fork
        self._advance = advance
        self._state = None
        self._clean = 0
        self._inputs = []

    def check(self, ids, predicted, gaps):
        start = len(self._inputs)
        self._inputs.extend(ids)
        if self._state is None and len(ids) == 1 and start == self._clean:
            self._clean += 1
            return
        for i, margin in enumerate(gaps):
            end = start + i + 1
            if margin <= _BOUNDARY_MARGIN:
                if self._state is None:
                    self._state = self._fork(self._clean)
                predicted[i] = self._advance(self._state, self._inputs[self._clean:end])
                self._clean = end
            # Later predictions are conditioned on a guess we rejected.
            if predicted[i] in self._eos or (i + 1 < len(ids) and predicted[i] != ids[i + 1]):
                break

    def trim(self, count):
        if not 0 < count <= len(self._inputs) - self._clean:
            raise ValueError("Rollback crosses a verified token")
        del self._inputs[-count:]


def _resolve_boundary(window, hidden, ids, predicted, gaps):
    """When each row matches scalar decoding, only rerank the uncertain row."""
    for i, gap in enumerate(gaps):
        if gap <= _BOUNDARY_MARGIN:
            scores = hidden[0, i:i + 1] @ window.weight.T
            predicted[i] = window.mx.argmax(scores).item()
        if predicted[i] in window.eos or (i + 1 < len(ids) and predicted[i] != ids[i + 1]):
            break


def _check_close_calls(ids, predicted, runners, gaps, penalties, decode, replay):
    """Recheck lexical near ties only while the proposed prefix is still valid.

    Batched and single-token attention can round close scores differently.
    Keep the ranking and the penalty against the proposed token in sync.
    """
    for j, distance in enumerate(gaps):
        if (distance <= 0.25 and decode([predicted[j]]).isalnum()
                and decode([runners[j]]).isalnum()):
            predicted[j], runners[j], gaps[j], penalty = replay(ids, j)
            if j < len(penalties):
                penalties[j] = penalty
        if j + 1 < len(ids) and predicted[j] != ids[j + 1]:
            break


def _verify_close_word(tokenizer, tokens, start, choices, draft, verify):
    """Resolve one possible repeat or skip without decoding the entire span again."""
    if not draft:
        return tokens
    for i in range(start + 1, len(tokens) - 1):
        best, other, margin = choices[i]
        if not 0 <= margin <= 0.25 or best != tokens[i]:
            continue
        word, alt = tokenizer.decode([best]), tokenizer.decode([other])
        if (not re.fullmatch(r"[\u4e00-\u9fff]{1,4}", word)
                or not re.fullmatch(r"[\u4e00-\u9fff]", alt) or alt in word
                or any(c in SPOKEN_FILLERS + "儿几第吗吧嘛呢呀" for c in word + alt)
                or _ANY_NUMERAL_RE.search(word + alt)):
            continue
        prefix = _letters(tokenizer.decode(tokens[start:i]))[-2:]
        following = _letters(tokenizer.decode(tokens[i + 1:i + 3]))[:2]
        if len(prefix) < 2 or _ANY_NUMERAL_RE.search(prefix[-1:]):
            continue
        if len(word) == 1:
            # The two decodes differ only in whether a syllable repeated.
            if margin or not tokenizer.decode([tokens[i - 1]]).endswith((word, alt)):
                continue
            replacement = [other]
        else:
            # A neutral syllable may have more than one spelling in a draft.
            # Ask the model for its spelling, never copy text from the draft.
            spellings = "的地得" if alt in "的地得" else alt
            if prefix + word in draft or sum(draft.count(prefix + c) for c in spellings) != 1:
                continue
            replacement = [other, best]
        before = prefix + word + following
        after = prefix + tokenizer.decode(replacement) + following
        if _NEGATION_RISK_RE.findall(before) != _NEGATION_RISK_RE.findall(after):
            continue
        expected_next = best if len(replacement) == 2 else tokens[i + 1]
        if not verify(tokens[:i], best, other, expected_next):
            return tokens
        return tokens[:i] + replacement + tokens[i + 1:]
    return tokens


def _verify_extension(window, tokens, start, choices, draft, supports):
    """A shorter frame suggestion must not hide a longer streaming word.

    A competing extension must survive a branch with the next accepted
    token. No prefixes or guesses on the branch enter the live cache.
    """
    decode = window.tokenizer.decode
    for i in range(start + 1, len(tokens) - 2):
        best, second, gap = choices[i]
        if tokens[i] != best or not 0 <= gap <= _MAX_MARGIN:
            continue
        old, other = decode([best]), decode([second])
        if len(old) < 2 or not other.startswith(old) or len(other) != len(old) + 1:
            continue
        prefix = _letters(decode(tokens[start:i]))
        tail = _letters(decode(tokens[i + 1:i + 4]))
        if (len(prefix) < 2 or len(tail) < 2 or prefix[-2:] + old + tail[:2] in draft
                or draft.count(prefix[-2:] + other + tail[:2]) != 1
                or other in _letters(window.context)
                or not _prefer_full_word(draft, prefix, old, other, decode([tokens[i + 1]]), gap)):
            continue
        if supports(i, second, tokens[i + 1]):
            return tokens[:i] + [second] + tokens[i + 1:]
    return tokens


def _ties(window, tokens, start, choices, draft):
    """Find a complete, draft-supported alternative to a numerical near tie.

    Frame proposals change batch sizes and can move an ambiguous score by
    one BF16 rounding step. Never shorten, remove a repeat or change a
    numeral, operator or negative. Require the actual continuation too.
    """
    decode = window.tokenizer.decode
    for i in range(max(16, start + 1), len(tokens) - 2):
        best, runner, margin = choices[i]
        if best != tokens[i] or not 0 <= margin <= .25:
            continue
        old, other = decode([best]), decode([runner])
        if (not _HAN.fullmatch(old) or not _HAN.fullmatch(other)
                or not len(old) <= len(other) <= 4 or other == old
                or other in _letters(window.context)):
            continue
        prefix = _letters(decode(tokens[start:i]))
        at = _match_end(draft, prefix)
        if at < 2 or not draft.startswith(other, at):
            continue
        after = at + len(other)
        if after < len(draft) and draft[after] == other[-1]:
            after += 1
        if len(other) > len(old):
            # A whole word against two split tokens. Preserve any following
            # numeral or repeated syllable and never suppress an entire token
            # unless the competing word contains more actual syllables.
            if not other.startswith(old) or i + 3 >= len(tokens):
                continue
            part = decode([tokens[i + 1]])
            if (not _HAN.fullmatch(part) or len(old + part) >= len(other)
                    or other.startswith(old + part) or part == old):
                continue
            previous, end = old + part, i + 2
        else:
            previous, end = old, i + 1
        right = _letters(decode(tokens[end:-1]))
        if right:
            # A short rival needs a longer continuation. Check at least
            # four characters together, including an unchanged successor.
            width = max(1, 4 - len(other))
            if len(right) < width or not draft.startswith(right[:width], after):
                continue
        elif after != len(draft) or len(prefix) < 4 or not draft.endswith(prefix[-4:] + other):
            continue
        left = prefix[-2:]
        if (len(left) < 2 or left + previous + right[:1] in draft
                or draft.find(left + other) != draft.rfind(left + other)
                or any(p.search(previous) or p.search(other)
                       or p.findall(prefix[-4:] + previous + right[:4])
                       != p.findall(prefix[-4:] + other + right[:4]) for p in _PROTECTED)):
            continue
        yield i, end, runner


def _stabilize(window, tokens, start, choices, draft):
    """Use only original audio and a fresh cache to break one disputed tie."""
    if not draft or len(choices) != len(tokens):
        return tokens
    candidates = list(_ties(window, tokens, start, choices, draft))
    if len(candidates) != 1:
        return tokens
    i, end, other = candidates[0]
    check = [other, *tokens[end:end + 2]]
    if len(check) == 3 and window.predicts(tokens[:i], check):
        return tokens[:i] + [other] + tokens[end:]
    return tokens


def _clause_rival(tokenizer, tokens, choices, left, word, right):
    """Require an untouched, unique local token sequence at the clause break."""
    if len(word) != 2 or len(tokens) != len(choices):
        return False
    source = tokenizer.decode(tokens)
    key = _letters(source)
    if key.count(left + right) != 1:
        return False
    for i in range(1, len(tokens)):
        best, runner, margin = choices[i]
        if (not 0 <= margin <= 8 or best != tokens[i]
                or tokenizer.decode([runner]) != word
                or not tokenizer.decode([best]).startswith(right)
                or tokenizer.decode([tokens[i - 1]]) not in ("，", ",", "。")):
            continue
        if _letters(tokenizer.decode(tokens[:i])).endswith(left):
            return True
    return False


def _check_span(window, text, start, end, word, center):
    """Require both local Qwen reads to predict the whole change and its successor."""
    tk = window.tokenizer
    words, offsets = normalize_words_with_offsets(text)
    if not 0 < start < end < len(offsets) or not 0 < center < window.audio.size / SAMPLE_RATE:
        return False
    left, right = offsets[start], offsets[end - 1] + 1
    if text[left:right] != words[start:end]:
        return False
    candidate = text[:left] + word + text[right:]
    original, tokens = tk.encode(text), tk.encode(candidate)
    if tk.decode(tokens) != candidate or tk.decode(original) != text:
        return False
    lo = 0
    while lo < min(len(original), len(tokens)) and original[lo] == tokens[lo]:
        lo += 1
    same = 0
    while lo + same < min(len(original), len(tokens)) and original[-same - 1] == tokens[-same - 1]:
        same += 1
    if not same or not 1 <= len(tokens) - same - lo <= 4:
        return False
    prefix = original[max(lo - 9, 0):lo]
    check = tuple(tokens[lo:len(tokens) - same + 1])
    if len(_letters(tk.decode(prefix))) < 2:
        return False
    expected = tk.decode(list(check))
    for seconds, rate in ((6, .95), (7, 1.12)):
        size = seconds * SAMPLE_RATE
        k = max(0, min(window.audio.size - size, round(center * SAMPLE_RATE) - size // 2))
        view = resample(window.audio[k:k + size], rate)
        _, reading = window.read_until(
            view, prefix, lambda y: y == expected, check, limit=len(check),
            first_min=1.5, rest_min=.5,
        )
        if reading != check:
            return False
    return True


class _DecodingPass:
    """A single cache, rollback history and draft buffer for one generation."""

    def __init__(self, audio, text: str, relisten: bool, acoustic=None):
        self.window = audio
        self.tokenizer = audio.tokenizer
        self.header = audio.header
        self.acoustic = acoustic
        self.late = None
        self.confirm = getattr(acoustic, "confirm", None)
        self.prefetch = getattr(acoustic, "prefetch", None)
        self._next_scan = 16
        self.track = None
        self.spoken = ""
        self.raw_draft = text
        self.draft = _letters(text)
        self.cache = audio.new_cache()
        self.choices = []
        self._single = False
        self.boundary = relisten
        self.replay_boundary = None
        if relisten:
            self.positions = [i for i, char in enumerate(text) if char.isalnum()]
            self.draft = "".join(text[i] for i in self.positions)
        if relisten and not audio.ordered_layers:
            cache, start = self.cache, audio.inputs.shape[1]
            self.replay_boundary = _BoundaryVerifier(
                lambda n: _cache_prefix(cache, start + n),
                lambda state, ids: audio.mx.argmax(audio.tokenwise(state, ids)[0]).item(),
                audio.eos,
            )

    def _timeline(self):
        if self.late is not None and self.late.ready() is True:
            self.acoustic, self.late = self.late, None
        if self.acoustic is not None:
            try:
                # Never hold the GPU indefinitely for an optional CPU pass.
                self.track = self.acoustic.result(timeout=0.25)
                if self.track is not None:
                    self.spoken = self.track.words
            except TimeoutError:
                # Continue with the draft. A late result may still inform
                # later proposals or the final review, without another wait.
                if callable(getattr(self.acoustic, "ready", None)):
                    self.late = self.acoustic
                logging.debug("逐帧识别超时，先用实时草稿")
            except Exception:
                logging.exception("逐帧识别失败，保留原有校正流程")
            finally:
                self.acoustic = None
        return self.track

    def _schedule_confirmation(self, prefix, count):
        if self.prefetch is None or count < self._next_scan:
            return
        try:
            if may_need_confirmation(prefix, self.track, self.draft, opening=self._next_scan == 16):
                self.prefetch()
                self.prefetch = None
        except Exception:
            logging.exception("跳过逐帧核对预读")
            self.prefetch = None
        self._next_scan = count + 9

    def _opening(self, emitted):
        """Group consecutive greedy steps. Stop before any lexical preference."""
        guesses = []
        source = self.draft
        prefix = _letters(self.tokenizer.decode(emitted))
        if not prefix or source.startswith(prefix):
            tail = source[len(prefix):]
        else:
            tail = _continuation(source, prefix)
        for token in self.tokenizer.encode(tail[:24])[:7]:
            future = emitted + guesses + [token]
            if len(future) + len(self.header) >= 12:
                break
            if len(future) + len(self.header) >= 6:
                accepted = _letters(self.tokenizer.decode(future))
                if _proposals(self.tokenizer, source, accepted, opening=True):
                    break
            guesses.append(token)
        return guesses

    def propose(self, tokens):
        self._single = False
        split = len(self.header)
        if (len(tokens) == 1 and split == 3 and tokens[0] == self.header[0]
                and getattr(self.window, "ordered_layers", None)):
            # A language marker is still only a guess. Stop at the first
            # mismatch, including non-Chinese speech, and roll back normally.
            self._single = True
            suffix = [] if self.boundary else self._opening([])
            return self.header[1:] + suffix
        if tokens[:split] != self.header:
            return []
        if self.boundary:
            if len(tokens) == split:
                return []
            emitted = self.tokenizer.decode(tokens[max(split, len(tokens) - 8):])
            tail = _boundary_continuation(self.raw_draft, self.positions, self.draft, emitted)
            return self.tokenizer.encode(tail) if tail else []
        if len(tokens) < 12 and getattr(self.window, "ordered_layers", None):
            emitted = tokens[split:]
            if len(tokens) >= 6:
                prefix = _letters(self.tokenizer.decode(emitted))
                guess = _proposals(self.tokenizer, self.draft, prefix, opening=True)
                if guess:
                    return guess
            self._single = True
            return self._opening(emitted)
        if len(tokens) < 6:
            return []
        prefix = _letters(self.tokenizer.decode(tokens[split:]))
        if len(tokens) >= 16 and self._timeline() is not None:
            self._schedule_confirmation(prefix, len(tokens))
            tail = _continuation(self.spoken, prefix, peaks=self.track.peaks)
            if tail:
                return self.tokenizer.encode(tail)[:4]
        return _proposals(self.tokenizer, self.draft, prefix, opening=len(tokens) < 12)[:4]

    def prefer(self, tokens, best, proposed, following, margin):
        if tokens[:len(self.header)] != self.header:
            return False
        decode = self.tokenizer.decode
        prefix = _letters(decode(tokens[len(self.header):]))
        return _prefer_full_word(
            self.draft, prefix, decode([best]), decode([proposed]), decode([following]), margin,
        )

    def supports_insertion(self, at: int, extra: int, expected: int) -> bool:
        """Distinguish possible insertions from rival spellings cheaply.

        An insertion has to preserve the next original token. Run just the
        alternative on a fork of the original prefix. Never append the
        checked branch to the main cache or use it to authorize an edit.
        """
        window = self.window
        offset = window.inputs.shape[1] + at
        fork = _cache_prefix(self.cache, offset)
        logits = window.tokenwise(fork, [extra])[0]
        penalty = (window.mx.max(logits) - logits[expected]).item()
        return penalty <= 4.0

    def replay(self, ids, position):
        mx = self.window.mx
        state = _cache_prefix(self.cache, self.cache.offset - len(ids))
        logits = self.window.tokenwise(state, ids[:position + 1])
        win, runner, margin = _top_two(mx, logits)
        mx.eval(win, runner, margin)
        winner = win.item()
        penalty = None
        if position + 1 < len(ids):
            penalty = (logits[0, winner] - logits[0, ids[position + 1]]).item()
        return winner, runner.item(), margin.item(), penalty

    def _greedy_steps(self, ids):
        """Share decoder loads but retain each original scalar vocabulary scoring."""
        audio = self.window
        hidden = audio.hidden(audio.embed(ids), self.cache, len(ids), ordered=True)[0]
        predicted = []
        for i, token in enumerate(ids):
            best, other, gap, _ = audio.ranker.rank(audio.mx, hidden[i:i + 1], [token])
            predicted.append(best[0])
            if self.boundary:
                if gap[0] <= _BOUNDARY_MARGIN:
                    scores = hidden[i:i + 1] @ audio.weight.T
                    predicted[-1] = audio.mx.argmax(scores).item()
            else:
                self.choices.append((best[0], other[0], gap[0]))
            if i + 1 < len(ids) and predicted[i] != ids[i + 1]:
                # Never rank a row conditioned on a rejected prefix.
                skip = len(ids) - i - 1
                predicted.extend([0] * skip)
                if not self.boundary:
                    self.choices.extend([(0, 0, 0.)] * skip)
                break
        # The opening is greedy, even when a suggestion is close.
        return predicted, [float("inf")] * (len(ids) - 1)

    def step(self, ids):
        audio = self.window
        if not ids:
            # Only the last prompt position predicts a generated token.
            ready = getattr(audio, "prepared", None)
            if ready is None:
                logits = audio.logits(audio.inputs, self.cache, 1)
            else:
                self.cache, logits = ready
                # A retry always gets a clean cache.
                audio.prepared = None
            if self.boundary:
                return audio.mx.argmax(logits, axis=1).tolist(), []
            best, other, gap = _top_two(audio.mx, logits)
            audio.mx.eval(best, other, gap)
            predicted, runners, gaps = best.tolist(), other.tolist(), gap.tolist()
            penalties = []
        else:
            if self._single and len(ids) > 1:
                return self._greedy_steps(ids)
            ordered = self.boundary and self.replay_boundary is None
            hidden = audio.hidden(audio.embed(ids), self.cache, len(ids), ordered=ordered)
            predicted, runners, gaps, penalties = audio.ranker.rank(audio.mx, hidden[0], ids)
            if self.boundary:
                if ordered:
                    _resolve_boundary(audio, hidden, ids, predicted, gaps)
                else:
                    self.replay_boundary.check(ids, predicted, gaps)
                return predicted, []
        if len(ids) > 1:
            _check_close_calls(
                ids, predicted, runners, gaps, penalties, self.tokenizer.decode, self.replay
            )
        self.choices.extend(zip(predicted, runners, gaps))
        return predicted, penalties

    def trim(self, count):
        if not 0 < count <= self.cache.offset - self.window.inputs.shape[1]:
            raise ValueError("Rollback crosses the audio prompt")
        if self.replay_boundary:
            self.replay_boundary.trim(count)
        if not self.boundary:
            del self.choices[-count:]
        # Keep the original cache object. The boundary verifier forks it later.
        self.cache.offset -= count
        self.cache.keys = [k[:, :, :self.cache.offset] for k in self.cache.keys]
        self.cache.values = [v[:, :, :self.cache.offset] for v in self.cache.values]

    def run(self, model, limit):
        if self.boundary:
            tokens = _generate(self.step, self.propose, self.trim, self.window.eos, limit, window=7)
            return model._decode_tokens(tokens, None)[0]

        original = _generate(self.step, self.propose, self.trim, self.window.eos, limit, self.prefer, window=7)
        start = len(self.header)
        if original[:start] != self.header or not start < len(original) < limit:
            return model._decode_tokens(original, None)[0]

        samples = self.window.audio.size
        tokens = original
        if samples * 1.08 <= 30 * SAMPLE_RATE:
            args = self.tokenizer, original, start, self.draft, self.choices
            def local_score(ratio, prefix, current, proposal):
                size = len(_letters(self.tokenizer.decode(original[start:])))
                return self.window.score(ratio, prefix, current, proposal, word_count=size)

            tokens = confirm_one(
                *args, self.window.score, local_score=local_score,
                supports_insertion=self.supports_insertion,
            )
            if tokens is original:
                tokens = _verify_close_word(
                    self.tokenizer, original, start, self.choices, self.draft, self.window.verify,
                )
        if tokens is original and samples <= 30 * SAMPLE_RATE:
            try:
                body = original[start:]
                reviewed = verify_phrase(self.window, body, self.choices[start:], self.draft)
                if reviewed is not body:
                    tokens = original[:start] + reviewed
            except Exception:
                logging.exception("MLX 短语核对失败，保留原文")
        if tokens is original and self._timeline() is not None:
            tokens = _verify_extension(
                self.window, original, start, self.choices, self.draft, self.supports_insertion,
            )
        if tokens is original and self.track is not None:
            try:
                tokens = _stabilize(self.window, original, start, self.choices, self.draft)
            except Exception:
                logging.exception("跳过极近分数的整段核对，保留原结果")
        text = model._decode_tokens(tokens, None)[0]
        if 8 * SAMPLE_RATE < samples <= 30 * SAMPLE_RATE:
            try:
                text = verify_gap(
                    text, self.raw_draft, samples, self.window.listen, self.tokenizer,
                    original[start:], self.choices[start:],
                )
            except Exception:
                logging.exception("MLX 局部复听失败，保留首次校正")
            try:
                def check(i, j, word, center):
                    return _check_span(self.window, text, i, j, word, center)

                def listen(a, b, left, word, right):
                    rival = _clause_rival(
                        self.tokenizer, original[start:-1], self.choices[start:-1],
                        left, word, right,
                    )
                    return confirm_clause(self.window, a, b, left, word, right, rival=rival)

                previous = text
                text = fill_gaps(
                    text, self._timeline(), self.raw_draft, self.tokenizer,
                    original[start:-1], self.choices[start:-1], self.window.context,
                    confirm=self.confirm, check=check, listen=listen, signal=self.window.audio,
                )
                if previous == text:
                    text = resolve_dispute(
                        self.window, text, self.track, self.draft, original[start:-1],
                        self.choices[start:-1], self.confirm,
                    )
                if self.track is not None and self.confirm and self.draft:
                    text = restore_question(
                        self.window, text, original[start:-1], self.choices[start:-1], self.track, self.confirm,
                    )
                if text.startswith("不") and self.track is not None and self.confirm:
                    text = restore_onset(
                        self.window, text, original[start:-1], self.choices[start:-1], self.draft, self.track,
                    )
            except Exception:
                logging.exception("逐帧核对失败，保留此前的校正")
        return text


def transcribe(
    model, audio, context: str, draft_text: str, max_tokens: int, *, relisten: bool = False,
    acoustic=None, prefix=None,
) -> str:
    """One recording window on the MLX inference worker."""
    with model._lock:
        window = AudioWindow(model, audio, context)
        if prefix is not None and not relisten:
            prefix.finish(window, _cache_prefix)
        try:
            return _DecodingPass(window, draft_text, relisten, acoustic).run(model, max_tokens)
        except (RuntimeError, ValueError, TypeError, AttributeError):
            if not window.ordered_layers:
                raise
            # A failed kernel may have consumed part of the prefix. Restart
            # from a fresh cache, keeping the audio and original recognizers.
            model._asr_ordered = None
            window.ordered_layers = None
            logging.exception("MLX 批量复核失败，重新执行逐词复核")
            return _DecodingPass(window, draft_text, relisten, acoustic).run(model, max_tokens)
