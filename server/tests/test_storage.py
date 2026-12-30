import struct
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage import MAX_WAV_SAMPLES, LectureStorage, validate_lecture_id


class LectureStorageTests(unittest.TestCase):
    def test_validate_lecture_id_rejects_traversal(self):
        for bad in ("", "../evil", "a/b", "a\\b", "..hidden", "bad id", "a\x00b", "trailing\n"):
            with self.assertRaises(ValueError):
                validate_lecture_id(bad)
        self.assertEqual(validate_lecture_id("lec_2026-12-20.v2"), "lec_2026-12-20.v2")

    def test_append_pcm_idempotent_overlap_and_out_of_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = LectureStorage(Path(tmp), "lec_01")
            c1 = b"\x01\x00" * 100
            c2 = b"\x02\x00" * 100

            status, acked, added = st.append_pcm(0, c1)
            self.assertEqual((status, acked, added), ("appended", 100, c1))

            # Full duplicate
            status, acked, added = st.append_pcm(0, c1)
            self.assertEqual((status, acked, added), ("duplicate", 100, b""))

            # Partial overlap (50..150)
            overlap = b"\x01\x00" * 50 + c2[:100]
            status, acked, added = st.append_pcm(50, overlap)
            self.assertEqual((status, acked, len(added)), ("trimmed", 150, 100))
            self.assertEqual(added, c2[:100])

            # Out-of-order rejected without allow_gap
            status, acked, added = st.append_pcm(200, c2)
            self.assertEqual((status, acked, added), ("out_of_order", 150, b""))

            # Remaining contiguous tail
            status, acked, added = st.append_pcm(150, c2[100:])
            self.assertEqual((status, acked, added), ("appended", 200, c2[100:]))

            st.flush_wav_header()
            self.assertEqual(st.read_pcm(0, 200), c1 + c2)
            self.assertEqual(st.read_pcm(50, 150), c1[100:] + c2[:100])
            st.close()

            with wave.open(str(st.wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnframes(), 200)
                self.assertEqual(wf.readframes(200), c1 + c2)

    def test_allow_gap_appends_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = LectureStorage(Path(tmp), "lec_gap")
            st.append_pcm(0, b"\x01\x00" * 10)
            status, acked, added = st.append_pcm(20, b"\x02\x00" * 10, allow_gap=True)
            self.assertEqual((status, acked, len(added)), ("appended", 30, 20))
            self.assertEqual(st.read_pcm(10, 20), bytes(20))
            self.assertEqual(st.read_pcm(20, 30), b"\x02\x00" * 10)
            st.close()

    def test_wav_size_limit_rejected_before_mutating_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = LectureStorage(Path(tmp), "lec_size")
            with self.assertRaisesRegex(ValueError, "RIFF"):
                st.append_pcm(MAX_WAV_SAMPLES, b"\x01\x00", allow_gap=True)
            self.assertEqual(st.acked_audio_samples, 0)
            self.assertEqual(st.wav_path.stat().st_size, 44)
            st.close()

    def test_save_state_atomic_and_load_if_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertIsNone(LectureStorage.load_if_exists(base, "missing"))

            st = LectureStorage(base, "lec_restore")
            st.append_pcm(0, b"\x05\x00" * 50)
            st.save_state({"doc_version": 3, "recognized_samples": 25}, transcript="测试文本")
            st.close()

            # Simulate crash leaving a dangling odd byte at end of WAV.
            with st.wav_path.open("ab") as fh:
                fh.write(b"\xff")

            loaded = LectureStorage.load_if_exists(base, "lec_restore")
            self.assertIsNotNone(loaded)
            st2, state = loaded
            self.assertEqual(st2.acked_audio_samples, 50)
            self.assertEqual(state["doc_version"], 3)
            self.assertEqual(state["recognized_samples"], 25)
            self.assertEqual(st2.txt_path.read_text(encoding="utf-8"), "测试文本")
            st2.close()

    def test_batched_wav_header_updates_and_immediate_read_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = LectureStorage(Path(tmp), "lec_batch", sample_rate=16000)
            chunk_100ms = b"\x03\x00" * 1600  # 1600 samples = 0.1s

            def read_header_sizes(path: Path) -> tuple[int, int]:
                raw = path.read_bytes()
                riff_size = struct.unpack_from("<I", raw, 4)[0]
                data_size = struct.unpack_from("<I", raw, 40)[0]
                return riff_size, data_size

            # Spy on _update_wav_header_inplace to verify we do NOT rewrite on every 100ms packet.
            with patch.object(st, "_update_wav_header_inplace", wraps=st._update_wav_header_inplace) as spy:
                for i in range(9):
                    st.append_pcm(i * 1600, chunk_100ms)
                # < 1.0s written: header rewrite must NOT have fired yet.
                self.assertEqual(spy.call_count, 0)
                self.assertEqual(read_header_sizes(st.wav_path), (36, 0))
                # Raw PCM is still immediately readable from disk!
                self.assertEqual(st.read_pcm(0, 9 * 1600), chunk_100ms * 9)

                # 10th 100ms packet crosses 1.0s (16000 samples) -> triggers exactly 1 header update.
                st.append_pcm(9 * 1600, chunk_100ms)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(read_header_sizes(st.wav_path), (36 + 16000 * 2, 16000 * 2))

                # Append 2 more 100ms packets (1.2s total) -> still only 1 auto header update.
                st.append_pcm(10 * 1600, chunk_100ms)
                st.append_pcm(11 * 1600, chunk_100ms)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(st.read_pcm(10 * 1600, 12 * 1600), chunk_100ms * 2)

            # close() must flush final exact RIFF/data sizes.
            st.close()
            expected_bytes = 12 * 1600 * 2
            self.assertEqual(read_header_sizes(st.wav_path), (36 + expected_bytes, expected_bytes))
            with wave.open(str(st.wav_path), "rb") as wf:
                self.assertEqual(wf.getnframes(), 12 * 1600)
                self.assertEqual(wf.readframes(12 * 1600), chunk_100ms * 12)

    def test_concurrent_save_state_thread_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = LectureStorage(Path(tmp), "lec_threads")
            errors: list[Exception] = []

            def writer(worker_id: int):
                try:
                    for j in range(15):
                        st.save_state({"worker": worker_id, "step": j}, transcript=f"w{worker_id}_s{j}")
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            loaded = st.load_state()
            self.assertIsNotNone(loaded)
            self.assertEqual(st.txt_path.read_text(encoding="utf-8"), f"w{loaded['worker']}_s{loaded['step']}")
            st.close()


if __name__ == "__main__":
    unittest.main()
