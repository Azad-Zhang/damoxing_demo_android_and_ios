#!/usr/bin/env python3
"""Prepare real-audio CANN DOPT calibration inputs for Parakeet encoder.

The output contains one directory per ONNX input. Every tensor uses DOPT's
magic-610 flexible-rank binary container so the original tensor dtype and
shape are preserved during offline INT8 calibration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import wave

import numpy as np
import onnxruntime as ort


SAMPLE_RATE = 16_000
WINDOW_SECONDS = 20
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
FEATURE_BINS = 128
FEATURE_FRAMES = WINDOW_SECONDS * 100 + 1
DOPT_FLEXIBLE_TENSOR_MAGIC = 610


def read_pcm16_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1:
            raise ValueError("Calibration WAV must be mono")
        if source.getsampwidth() != 2:
            raise ValueError("Calibration WAV must be PCM16")
        if source.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Calibration WAV must be {SAMPLE_RATE} Hz")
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


def write_dopt_tensor(path: Path, tensor: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(tensor)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        output.write(
            struct.pack(
                f"<{2 + contiguous.ndim}I",
                DOPT_FLEXIBLE_TENSOR_MAGIC,
                contiguous.ndim,
                *contiguous.shape,
            )
        )
        output.write(contiguous.tobytes(order="C"))


def write_calibration_config(output_dir: Path) -> Path:
    config_path = output_dir / "calibration.prototxt"
    audio_path = (output_dir / "audio_signal.bin").resolve()
    length_path = (output_dir / "length.bin").resolve()
    config_path.write_text(
        "\n".join(
            [
                "strategy: 'Quant_INT8-8'",
                "device: USE_CPU",
                "preprocess_parameter:",
                "{",
                "    input_type: BINARY",
                f'    input_file_path: "{audio_path}"',
                "}",
                "preprocess_parameter:",
                "{",
                "    input_type: BINARY",
                f'    input_file_path: "{length_path}"',
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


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
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    session = ort.InferenceSession(
        str(args.preprocessor), providers=["CPUExecutionProvider"]
    )

    manifest_samples: list[dict[str, int]] = []
    calibration_features: list[np.ndarray] = []
    calibration_lengths: list[np.ndarray] = []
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
        features = np.asarray(features, dtype="<f4")
        feature_lengths = np.asarray(feature_lengths, dtype="<i8")
        if features.shape != (1, FEATURE_BINS, FEATURE_FRAMES):
            raise ValueError(f"Unexpected feature shape: {features.shape}")
        if feature_lengths.shape != (1,):
            raise ValueError(f"Unexpected length shape: {feature_lengths.shape}")

        write_dopt_tensor(
            output_dir / "audio_signal" / f"{index:02d}.bin", features
        )
        write_dopt_tensor(
            output_dir / "length" / f"{index:02d}.bin", feature_lengths
        )
        calibration_features.append(features)
        calibration_lengths.append(feature_lengths)
        manifest_samples.append(
            {
                "index": index,
                "offset_samples": offset,
                "available_samples": available,
                "feature_length": int(feature_lengths[0]),
            }
        )

    write_dopt_tensor(
        output_dir / "audio_signal.bin",
        np.concatenate(calibration_features, axis=0),
    )
    write_dopt_tensor(
        output_dir / "length.bin",
        # DOPT's BINARY loader always decodes payloads as float32 before it
        # adapts them to the ONNX input. Keep the per-window audit tensors as
        # INT64, but use the loader's required storage type here.
        np.concatenate(calibration_lengths, axis=0).astype("<f4"),
    )
    config_path = write_calibration_config(output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "wav": str(args.wav.resolve()),
                "sample_rate": SAMPLE_RATE,
                "window_seconds": WINDOW_SECONDS,
                "audio_signal": {
                    "shape": [1, FEATURE_BINS, FEATURE_FRAMES],
                    "dtype": "float32",
                },
                "length": {
                    "shape": [1],
                    "model_dtype": "int64",
                    "dopt_storage_dtype": "float32",
                },
                "samples": manifest_samples,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(manifest_samples)} calibration windows to {output_dir}")
    print(config_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
