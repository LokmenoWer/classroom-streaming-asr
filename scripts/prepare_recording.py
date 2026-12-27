"""Convert a local Voice Memo once for both ASR runs, without loading it into RAM."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from xml.etree import ElementTree

import soundfile as sf

RATE = 16_000
BLOCK = RATE * 10


def _file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _decode(source, work):
    """Use Core Audio on macOS, including Voice Memos without an FFmpeg install."""
    if source.suffix.lower() == ".wav":
        audio = sf.info(source)
        if (audio.samplerate, audio.channels, audio.subtype) == (RATE, 1, "PCM_16"):
            return source, audio.frames / RATE
    if sys.platform == "darwin":
        info = subprocess.check_output(["/usr/bin/afinfo", "-x", str(source)])
        xml = ElementTree.fromstring(info.decode("utf-8", errors="replace"))
        tracks = xml.findall(".//{*}track")
        if len(tracks) != 1:
            raise ValueError("Expected one audio track with a known duration")
        track, = tracks
        options = []
        if float(track.findtext("{*}sample_rate", "0")) != RATE:
            options += ["-r", "127"]
        if int(track.findtext("{*}num_channels", "0")) != 1:
            options += ["-c", "1", "--mix"]
        decoded = work / "mono.caf"
        subprocess.run([
            "/usr/bin/afconvert", str(source), str(decoded), "-f", "caff",
            "-d", f"LEI16@{RATE}", *options,
        ], check=True)
        return decoded, float(track.findtext("{*}duration", "0"))

    info = subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "a",
        "-show_entries", "stream=duration:format=duration", "-of", "json", str(source),
    ])
    metadata = json.loads(info)
    if len(metadata["streams"]) != 1:
        raise ValueError("Expected one audio track")
    duration = metadata["streams"][0].get("duration") or metadata["format"]["duration"]
    decoded = work / "mono.wav"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-protocol_whitelist", "file",
        "-i", str(source), "-map", "0:a:0", "-vn", "-map_metadata", "-1",
        "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(decoded),
    ], check=True)
    return decoded, float(duration)


def _canonical_wav(decoded, output, duration):
    # afconvert can produce WAVE_FORMAT_EXTENSIBLE even for mono recordings.
    # Python 3.11's wave reader requires the standard PCM header.
    digest = hashlib.sha256()
    samples = 0
    with sf.SoundFile(decoded) as audio, wave.open(str(output), "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", ""))
        if (audio.samplerate, audio.channels, audio.subtype) != (RATE, 1, "PCM_16"):
            raise ValueError("Decoder did not return mono PCM16 at 16 kHz")
        for block in audio.blocks(blocksize=BLOCK, dtype="int16"):
            pcm = block.astype("<i2", copy=False).tobytes()
            writer.writeframesraw(pcm)
            digest.update(pcm)
            samples += len(block)
        if not samples or samples != audio.frames:
            raise ValueError("Empty or truncated decoded audio")
    if not math.isfinite(duration) or duration <= 0 or abs(samples / RATE - duration) > 0.25:
        raise ValueError("Decoded duration differs from the source recording")
    check = hashlib.sha256()
    with wave.open(str(output), "rb") as wav:
        while block := wav.readframes(BLOCK):
            check.update(block)
        if wav.getnframes() != samples or check.digest() != digest.digest():
            raise ValueError("WAV verification failed")
    return {"samples": samples, "duration_sec": samples / RATE, "pcm_sha256": digest.hexdigest()}


def prepare(source: Path, output: Path) -> dict:
    source = source.resolve(strict=True)
    if not source.is_file() or output.suffix.lower() != ".wav":
        raise ValueError("Expected a local recording and a .wav destination")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    original = _file_digest(source)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        decoded, duration = _decode(source, work)
        wav = work / "verified.wav"
        result = _canonical_wav(decoded, wav, duration)
        if _file_digest(source) != original:
            raise ValueError("Recording changed during conversion")
        # Publish only verified data, without replacing an existing path.
        wav.chmod(0o600)
        os.link(wav, output)
    return {**result, "source_sha256": original}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        report = prepare(args.source, args.output)
    except (OSError, ValueError, KeyError, ElementTree.ParseError, sf.LibsndfileError,
            subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
