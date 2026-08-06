#!/usr/bin/env python3
"""Patch ORT-folded convolution bias constants to TensorFlow channel-last."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def patch(input_path: Path, output_path: Path) -> None:
    model = onnx.load(input_path)
    changed = 0
    for index, initializer in enumerate(model.graph.initializer):
        if "bias_reshape_output" not in initializer.name:
            continue
        value = numpy_helper.to_array(initializer)
        replacement: np.ndarray | None = None
        if value.ndim == 4 and value.shape[0] == value.shape[2] == value.shape[3] == 1:
            replacement = value.reshape(1, 1, 1, value.shape[1])
        elif value.ndim == 3 and value.shape[0] == value.shape[2] == 1:
            replacement = value.reshape(1, 1, value.shape[1])
        if replacement is None:
            continue
        model.graph.initializer[index].CopyFrom(
            numpy_helper.from_array(replacement, initializer.name),
        )
        changed += 1

    if changed == 0:
        raise RuntimeError("No ORT-folded convolution bias constants were updated")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output_path)
    print(f"Patched {changed} channel-last bias constants in {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
