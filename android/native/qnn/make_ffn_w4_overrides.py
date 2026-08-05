#!/usr/bin/env python3
"""Keep calibrated W8 encodings for every non-FFN encoder parameter.

Run the QAIRT converter once at W8/A16 with ``--dump_encoding_json`` and pass
the resulting encodings here. The generated override removes the 96
FastConformer FFN MatMul weights. A second converter pass must use
``--weights_bitwidth 4`` plus this override, so only those omitted weights use
W4 while all other parameters retain their calibrated W8 encodings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx


def is_ffn_weight_node(node: onnx.NodeProto) -> bool:
    return (
        node.op_type == "MatMul"
        and "/feed_forward" in node.name
        and "/linear" in node.name
        and node.name.endswith("/MatMul")
        and len(node.input) >= 2
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--baseline-encodings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    model = onnx.load(args.model, load_external_data=False)
    ffn_weights: set[str] = set()

    for node in model.graph.node:
        if not is_ffn_weight_node(node):
            continue
        ffn_weights.add(node.input[1])

    if len(ffn_weights) != 96:
        raise ValueError(f"Expected 96 FFN MatMul weights, found {len(ffn_weights)}")

    baseline = json.loads(args.baseline_encodings.read_text(encoding="utf-8"))
    baseline_params = baseline.get("param_encodings")
    if not isinstance(baseline_params, dict):
        raise ValueError("Baseline encodings do not contain param_encodings")

    missing = sorted(ffn_weights.difference(baseline_params))
    if missing:
        raise ValueError(
            "Baseline W8 encodings are missing FFN weights; pass the unfiltered "
            f"W8 dump (first missing tensor: {missing[0]})"
        )

    overrides = {
        name: encodings
        for name, encodings in baseline_params.items()
        if name not in ffn_weights
    }
    invalid = [
        name
        for name, encodings in overrides.items()
        if not isinstance(encodings, list)
        or not encodings
        or any(encoding.get("bitwidth") != 8 for encoding in encodings)
    ]
    if invalid:
        raise ValueError(
            "Every retained parameter must have calibrated W8 encodings "
            f"(first invalid tensor: {invalid[0]})"
        )

    document = {
        "activation_encodings": {},
        "param_encodings": overrides,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"Omitted {len(ffn_weights)} FFN tensors for converter-default W4; "
        f"retained {len(overrides)} calibrated W8 tensors in {args.output}"
    )


if __name__ == "__main__":
    main()
