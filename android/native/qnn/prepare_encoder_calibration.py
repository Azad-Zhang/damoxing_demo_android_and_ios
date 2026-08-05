#!/usr/bin/env python3
"""Create fixed 20-second Parakeet encoder calibration tensors.

The mel tensors are produced by the public NeMo ONNX preprocessor so the
offline QAIRT quantizer sees the same input distribution as the Android app.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import wave

import numpy as np
import onnxruntime as ort


SAMPLE_RATE = 16_000
WINDOW_SECONDS = 20
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
FEATURE_FRAMES = WINDOW_SECONDS * 100 + 1


def read_pcm16_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1:
            raise ValueError("Calibration WAV must be mono")
        if source.getsampwidth() != 2:
            raise ValueError("Calibration WAV must be PCM16")
        if source.getframerate() != SAMPLE_RATE:
            raise ValueError("Calibration WAV must be 16 kHz")
        samples = np.frombuffer(
            source.readframes(source.getnframes()), dtype="<i2"
        ).astype(np.float32)
    return samples / 32768.0


def window_offsets(sample_count: int, count: int) -> list[int]:
    offsets = list(range(0, max(sample_count, 1), WINDOW_SAMPLES))
    if len(offsets) < count:
        raise ValueError(
            f"Requested {count} calibration windows, but the WAV only has "
            f"{len(offsets)} non-overlapping 20-second windows"
        )
    return offsets[:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocessor", required=True, type=Path)
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=35)
    args = parser.parse_args()

    if args.samples <= 0:
        raise ValueError("--samples must be positive")

    audio = read_pcm16_mono(args.wav)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    session = ort.InferenceSession(
        str(args.preprocessor), providers=["CPUExecutionProvider"]
    )

    input_lines: list[str] = []
    for index, offset in enumerate(window_offsets(len(audio), args.samples)):
        window = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        available = min(WINDOW_SAMPLES, len(audio) - offset)
        if available > 0:
            window[:available] = audio[offset : offset + available]

        features, feature_lengths = session.run(
            None,
            {
                "waveforms": window[None, :],
                "waveforms_lens": np.asarray([available], dtype=np.int64),
            },
        )
        if features.shape != (1, 128, FEATURE_FRAMES):
            raise ValueError(f"Unexpected feature shape: {features.shape}")

        feature_path = (args.output_dir / f"audio_signal_{index:02d}.raw").resolve()
        length_path = (args.output_dir / f"length_{index:02d}.raw").resolve()
        np.asarray(features, dtype="<f4").tofile(feature_path)
        # QAIRT lowers the ONNX INT64 length input to an external INT32 tensor.
        np.asarray(feature_lengths, dtype="<i4").tofile(length_path)
        input_lines.append(
            f"audio_signal:={feature_path} length:={length_path}"
        )

    input_list = args.output_dir / "input_list.txt"
    input_list.write_text("\n".join(input_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(input_lines)} calibration windows to {args.output_dir}")
    print(input_list)


if __name__ == "__main__":
    main()
