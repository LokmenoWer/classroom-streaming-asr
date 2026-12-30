"""CPU-only tests for the single-use cache used during live dictation."""
import hashlib
import sys
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asr_server
import mlx_prefix as mp
from audio import AudioBuffer, SAMPLE_RATE
from mlx_decode import _DecodingPass


class PrefillTests(unittest.TestCase):
    def setUp(self):
        self.executor = Mock()
        self.model = Mock()
        self.p = mp.LivePrefix(self.executor, self.model, " 课 ")
        self.voice = b"\x11\x19" * (18 * SAMPLE_RATE)
        self.digest = hashlib.sha256(self.voice[:2 * mp._SECOND]).digest()

    def test_activation(self):
        for overrides, on in (
            ({}, True), ({"mlx_speculative": False}, False),
            ({"mlx_prefill": False}, False), ({"mlx_model": "custom"}, False),
        ):
            with self.subTest(overrides=overrides), patch.object(asr_server, "MLXQwenCorrector") as new:
                asr_server.create_corrector(dict(overrides, qwen_backend="mlx"))
                self.assertEqual(new.return_value.enable_prefill.call_count, int(on))

    def test_any_draft_period_schedules_one_immutable_prefix_per_block(self):
        for ms in (300, 360, 480):
            with self.subTest(ms=ms):
                self.executor.reset_mock()
                self.executor.submit.return_value.done.return_value = True
                audio = AudioBuffer({"draft_ms": ms})
                for chunk, segment in audio.feed(self.voice, final=True):
                    if segment is None:
                        self.p.offer(audio)
                self.assertEqual(self.executor.submit.call_count, 2)
                for call, n in zip(self.executor.submit.call_args_list, (mp._FIRST, mp._SECOND), strict=True):
                    method, pcm, _ = call.args
                    self.assertEqual(method, self.p._prepare)
                    self.assertIsInstance(pcm, bytes)
                    self.assertEqual(pcm, self.voice[:2 * n])

    def test_skip_when_busy_quiet_or_near_cut(self):
        audio = AudioBuffer()
        audio.pcm.extend(self.voice)
        audio.total_samples = mp._SECOND
        self.p.task = Future()
        self.p.offer(audio)
        self.p.task.set_result(None)
        audio.quiet_frames = 1
        self.p.offer(audio)
        audio.quiet_frames = 0
        audio.maximum = 16.5
        self.p.offer(audio)
        audio.maximum = 30.
        self.p.offer(audio)
        self.executor.submit.assert_not_called()
        audio.maximum = 20.
        self.executor.submit.side_effect = RuntimeError("shutdown")
        self.p.offer(audio)
        self.p.offer(audio)
        self.executor.submit.assert_called_once()
        self.assertFalse(self.p.enabled)

    def test_queued_job_cannot_overwrite_new_work(self):
        with patch.object(mp, "AudioWindow") as make:
            self.p._prepare(self.voice[:2 * mp._SECOND], time.monotonic() - 1)
            self.p._prepare(b"short", time.monotonic())
            make.assert_not_called()
        self.assertTrue(self.p.enabled)
        self.assertIsNone(self.p.saved)

    def test_require_matching_prompt_exact_pcm_and_live_age(self):
        for pcm, ctx, age in (
            (b"!" + self.voice[1:], "课", 0),
            (self.voice, "不同", 0),
            (self.voice, "课", 11),
            (self.voice[:2 * mp._SECOND - 2], "课", 0),
            (self.voice * 2, "课", 0),
        ):
            with self.subTest(length=len(pcm), context=ctx, age=age):
                self.p.saved = mp._Slot(2 * mp._SECOND, self.digest, time.monotonic() - age, None, None, None, None)
                self.assertFalse(self.p.matches(pcm, ctx))
                self.assertIsNone(self.p.saved)
        self.p.saved = mp._Slot(2 * mp._SECOND, self.digest, time.monotonic(), None, None, None, None)
        self.assertTrue(self.p.matches(self.voice[:-2] + b"aa", "课"))

    def finish(self, *, floor=0., prompt=1., same=True, error=None):
        mel = np.zeros((2, 2 * mp._BLOCK + 48))
        head = np.ones((1, 3, 2))
        self.p.saved = mp._Slot(2 * mp._SECOND, self.digest, time.monotonic(), mel[:, :2 * mp._BLOCK] + floor, head,
                        head * prompt, SimpleNamespace(offset=3))
        window = SimpleNamespace(
            audio=None, context="课", encoder=Mock(), condition=Mock(return_value=head),
            inputs="full", mx=SimpleNamespace(
                eval=Mock(), array_equal=lambda x, y: np.asarray(np.array_equal(x, y)),
            ),
        )
        state = SimpleNamespace(keys=[1], values=[2])
        with patch.object(mp, "log_mel_spectrogram", return_value=mel), \
                patch.object(mp, "_extend", return_value=head, side_effect=error), \
                patch.object(mp, "_advance", return_value=(state, "scores")), \
                patch.object(mp, "_matches", return_value=same) as check:
            self.p.finish(window, None)
            self.p.finish(window, None)
            self.assertIsNone(self.p.saved)
        return window, check

    def test_loud_tail_or_changed_prompt_abandon_only_one_window(self):
        for kwargs in ({"floor": 1e-7}, {"prompt": 2.}):
            window, check = self.finish(**kwargs)
            check.assert_not_called()
            self.assertFalse(hasattr(window, "prepared"))
            self.assertTrue(self.p.enabled)
            self.assertEqual(window.inputs, "full")

    def test_disable_on_failed_equivalence_or_runtime_error(self):
        for kwargs in ({"same": False}, {"error": RuntimeError("unsupported")}):
            self.p.enabled = True
            with self.assertLogs(level="WARNING"):
                window, _ = self.finish(**kwargs)
            self.assertFalse(hasattr(window, "prepared"))
            self.assertFalse(self.p.enabled)
            self.assertEqual(window.inputs, "full")

    def test_check_before_handoff_keeps_real_kv_and_its_offset(self):
        from contextlib import nullcontext
        from types import SimpleNamespace as State

        self.model._lock = nullcontext()
        fake = Mock()
        fake.audio = np.zeros(mp._SECOND)
        fake.encoder.config.n_window_infer = 800
        fake.encoder.return_value = np.ones((1, 208, 16))
        fake.condition.return_value = np.zeros((1, 232, 16))
        fake.decoder.layers = []
        real = State(offset=208, keys=[np.zeros((1, 1, 208, 1))], values=[np.ones((1, 1, 208, 1))])
        fake.new_cache.return_value = real
        mel = np.zeros((128, 1620))

        def verify(window, previous, head, source, fork, trim):
            self.assertIsNot(fork, real)
            self.assertIsNot(fork.keys, real.keys)
            self.assertEqual(fork.offset, 208)
            fork.offset = 250
            fork.keys.clear()
            self.p.checked.add(2 * mp._BLOCK)

        with (patch.object(mp, "AudioWindow", return_value=fake),
              patch.object(mp, "log_mel_spectrogram", return_value=mel),
              patch.object(self.p, "_resume", side_effect=verify) as check):
            self.p._prepare(self.voice[:2 * mp._SECOND], time.monotonic())
            self.assertTrue(self.p.enabled)
            self.assertIs(self.p.saved[-1], real)
            self.assertEqual(real.offset, 208)
            self.assertEqual(len(real.keys), 1)
            self.p._prepare(self.voice[:2 * mp._SECOND], time.monotonic())
            check.assert_called_once()

    def test_hand_off_exactly_once(self):
        window, check = self.finish()
        check.assert_called_once()
        again, check = self.finish()
        check.assert_not_called()
        self.assertIsNot(again.prepared[0], window.prepared[0])
        window.tokenizer, window.header = Mock(), []
        window.mx.argmax = Mock(return_value=np.array([13]))
        window.new_cache = Mock(return_value="cold")
        window.logits = Mock(return_value="full")
        window.ordered_layers = True
        state = window.prepared[0]
        # Only the first empty step may consume the prepared cache.
        first = _DecodingPass(window, "听", True)
        self.assertEqual(first.step([]), ([13], []))
        self.assertIs(first.cache, state)
        self.assertIsNone(window.prepared)
        window.logits.assert_not_called()
        second = _DecodingPass(window, "听", True)
        second.step([])
        window.logits.assert_called_once_with(window.inputs, "cold", 1)

    def test_first_offer_skips_early_cut_configuration_and_non_speech(self):
        audio = AudioBuffer({"min_segment_seconds": 7.5})
        audio.pcm.extend(self.voice)
        audio.total_samples = mp._FIRST
        self.p.offer(audio)
        audio.minimum = 10
        audio.quiet_frames = 1
        self.p.offer(audio)
        self.executor.submit.assert_not_called()
        audio.quiet_frames = 0
        self.p.offer(audio)
        self.executor.submit.assert_called_once()
        self.assertEqual(self.executor.submit.call_args.args[1], self.voice[:2 * mp._FIRST])

    def test_growth_requires_same_spectrogram(self):
        mel = np.arange(2 * mp._BLOCK, dtype=np.float32)[None]
        prev = mp._Slot(2 * mp._FIRST, b"", 0., mel[:, :mp._BLOCK], "head",
                        np.zeros((1, 129, 4)), SimpleNamespace(offset=129))
        fake = Mock()
        fake.mx.array_equal = lambda x, y: np.asarray(np.array_equal(x, y))
        fake.encoder.return_value = np.ones((1, 208, 4))
        fake.condition.return_value = np.zeros((1, 227, 4))
        with (patch.object(mp, "_extend", return_value="updated") as extend,
              patch.object(mp, "_advance", return_value=("new", None)) as grow):
            head, source, state = self.p._start(fake, mel, prev)
            self.assertEqual(head, "updated")
            self.assertEqual(source.shape, (1, 208, 4))
            self.assertEqual(state, "new")
            self.assertIs(grow.call_args.args[2], prev.state)
            fake.encoder.assert_not_called()
            fake.hidden.assert_not_called()
            changed = mel.copy()
            changed[0, 1] = .125
            head, source, state = self.p._start(fake, changed, prev)
            self.assertIs(head, fake.encoder.return_value)
            self.assertEqual(source.shape, (1, 208, 4))
            grow.assert_called_once()
            self.assertIs(state, fake.new_cache.return_value)
            fake.encoder.assert_called_once()
            extend.assert_called_once()

    def test_individual_projections_never_expose_padding_to_attention(self):
        data = np.arange(72).reshape(1, 24, 3)
        op = Mock(side_effect=lambda x: x + 1)
        for n in (17, 24, 65, 129):
            result = mp._MinRows(np, op, n)(data)
            np.testing.assert_array_equal(result, data + 1)
            arg = op.call_args.args[0]
            self.assertEqual(arg.shape, (1, max(24, n), 3))
            self.assertFalse(arg[:, 24:].any())

    def test_empty_context_does_not_cache_terminal_or_padding(self):
        w = Mock()
        w.encoder.return_value = np.ones((1, mp._TOKENS, 4))
        w.condition.return_value = np.full((1, 120, 4), 7)
        w.mx.pad = np.pad
        w.pad = 999
        w.tokenizer.build_prompt.return_value = [0] * 9 + [999] * mp._TOKENS + [1] * 7
        cache = SimpleNamespace(offset=mp._ROWS, keys=[np.ones((1, 1, mp._ROWS, 1))],
                                values=[np.ones((1, 1, mp._ROWS, 1))])
        w.new_cache.return_value = cache
        p = mp.LivePrefix(self.executor, self.model, "")
        _, source, result = p._start(w, np.empty((2, mp._BLOCK)), None)
        self.assertEqual(source.shape, (1, 113, 4))
        batch = w.hidden.call_args.args[0]
        self.assertEqual(batch.shape, (1, mp._ROWS, 4))
        self.assertTrue(np.all(batch[:, 113:] == 0))
        self.assertEqual(result.offset, 113)
        self.assertEqual(result.keys[0].shape[2], 113)
        self.assertEqual(result.values[0].shape[2], 113)
        self.assertEqual(cache.offset, mp._ROWS)
