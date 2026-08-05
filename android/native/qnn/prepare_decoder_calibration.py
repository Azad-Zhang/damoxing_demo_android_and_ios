#!/usr/bin/env python3
"""Create representative single-step Parakeet decoder calibration tensors.

The script runs the public encoder on the already prepared real-audio mel
windows, then follows the TDT greedy decoding loop while capturing decoder
inputs. This calibrates both encoder projections and recurrent state ranges
with model-produced values instead of synthetic random tensors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


ENCODER_CHANNELS = 1024
DECODER_LAYERS = 2
DECODER_HIDDEN = 640
VOCABULARY_SIZE = 1025
BLANK_TOKEN = 1024
DURATION_BINS = 5


def calibration_pairs(input_list: Path) -> list[tuple[Path, Path]]:
    def resolve(raw_path: str) -> Path:
        path = Path(raw_path)
        if path.exists():
            return path
        sibling = input_list.parent / path.name
        if sibling.exists():
            return sibling
        raise FileNotFoundError(path)

    pairs: list[tuple[Path, Path]] = []
    for line in input_list.read_text(encoding="utf-8").splitlines():
        values: dict[str, Path] = {}
        for field in line.split():
            name, raw_path = field.split(":=", maxsplit=1)
            values[name] = resolve(raw_path)
        pairs.append((values["audio_signal"], values["length"]))
    if not pairs:
        raise ValueError(f"No calibration inputs found in {input_list}")
    return pairs


def write_sample(
    output_dir: Path,
    index: int,
    encoder_frame: np.ndarray,
    target: int,
    state_h: np.ndarray,
    state_c: np.ndarray,
) -> str:
    tensors = {
        "encoder_outputs": np.asarray(encoder_frame, dtype="<f4"),
        "targets": np.asarray([[target]], dtype="<i4"),
        "target_length": np.asarray([1], dtype="<i4"),
        "input_states_1": np.asarray(state_h, dtype="<f4"),
        "input_states_2": np.asarray(state_c, dtype="<f4"),
    }
    fields: list[str] = []
    for name, tensor in tensors.items():
        path = (output_dir / f"{name}_{index:03d}.raw").resolve()
        tensor.tofile(path)
        fields.append(f"{name}:={path}")
    return " ".join(fields)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--encoder-input-list", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()

    if args.samples <= 0:
        raise ValueError("--samples must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = ort.InferenceSession(str(args.encoder), providers=["CPUExecutionProvider"])
    decoder = ort.InferenceSession(str(args.decoder), providers=["CPUExecutionProvider"])

    lines: list[str] = []
    for feature_path, length_path in calibration_pairs(args.encoder_input_list):
        features = np.fromfile(feature_path, dtype="<f4").reshape(1, 128, 2001)
        if length_path.stat().st_size == np.dtype("<i4").itemsize:
            feature_length = np.fromfile(length_path, dtype="<i4").astype(np.int64)
        else:
            feature_length = np.fromfile(length_path, dtype="<i8")
        feature_length = feature_length.reshape(1)
        encoded, encoded_length = encoder.run(
            None, {"audio_signal": features, "length": feature_length}
        )
        valid_frames = min(int(encoded_length[0]), encoded.shape[2])

        state_h = np.zeros((DECODER_LAYERS, 1, DECODER_HIDDEN), dtype=np.float32)
        state_c = np.zeros_like(state_h)
        last_token = BLANK_TOKEN
        time = 0
        emitted_at_time = 0
        while time < valid_frames and len(lines) < args.samples:
            frame = np.ascontiguousarray(encoded[:, :, time : time + 1])
            lines.append(
                write_sample(
                    args.output_dir,
                    len(lines),
                    frame,
                    last_token,
                    state_h,
                    state_c,
                )
            )
            logits, _, next_h, next_c = decoder.run(
                None,
                {
                    "encoder_outputs": frame,
                    "targets": np.asarray([[last_token]], dtype=np.int32),
                    "target_length": np.asarray([1], dtype=np.int32),
                    "input_states_1": state_h,
                    "input_states_2": state_c,
                },
            )
            scores = logits.reshape(-1)
            token = int(np.argmax(scores[:VOCABULARY_SIZE]))
            duration = int(
                np.argmax(
                    scores[VOCABULARY_SIZE : VOCABULARY_SIZE + DURATION_BINS]
                )
            )
            if token != BLANK_TOKEN:
                state_h = np.asarray(next_h, dtype=np.float32)
                state_c = np.asarray(next_c, dtype=np.float32)
                last_token = token
                emitted_at_time += 1

            if duration > 0:
                time += duration
                emitted_at_time = 0
            elif token == BLANK_TOKEN or emitted_at_time >= 10:
                time += 1
                emitted_at_time = 0

        if len(lines) >= args.samples:
            break

    if len(lines) != args.samples:
        raise ValueError(f"Requested {args.samples} samples but produced {len(lines)}")

    input_list = args.output_dir / "input_list.txt"
    input_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} decoder calibration steps to {args.output_dir}")
    print(input_list)


if __name__ == "__main__":
    main()
