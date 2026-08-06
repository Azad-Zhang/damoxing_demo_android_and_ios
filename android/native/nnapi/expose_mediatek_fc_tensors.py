#!/usr/bin/env python3
"""Expose builtin FullyConnected inputs and outputs for calibration runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flatbuffers

try:
    from tensorflow.lite.python import schema_py_generated as schema
except ModuleNotFoundError:
    import schema_py_generated as schema


VULKAN_FULLY_CONNECTED = b"MTKEXT_VULKAN_FULLY_CONNECTED"


def expose(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    include_vulkan_fc: bool,
) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected one TFLite subgraph")
    subgraph = model.subgraphs[0]
    original_outputs = [int(value) for value in subgraph.outputs]
    graph_outputs = list(original_outputs)
    exposed = set(original_outputs)
    entries: list[dict[str, object]] = []

    for operator_index, operator in enumerate(subgraph.operators):
        code = model.operatorCodes[operator.opcodeIndex]
        is_builtin_fc = code.builtinCode == schema.BuiltinOperator.FULLY_CONNECTED
        is_vulkan_fc = (
            code.builtinCode == schema.BuiltinOperator.CUSTOM
            and code.customCode == VULKAN_FULLY_CONNECTED
        )
        if not is_builtin_fc and not (include_vulkan_fc and is_vulkan_fc):
            continue
        for role, tensor_index in (
            ("input", int(operator.inputs[0])),
            ("output", int(operator.outputs[0])),
        ):
            if tensor_index not in exposed:
                graph_outputs.append(tensor_index)
                exposed.add(tensor_index)
            tensor = subgraph.tensors[tensor_index]
            entries.append(
                {
                    "operator": operator_index,
                    "role": role,
                    "tensor": tensor_index,
                    "name": (tensor.name or b"").decode("utf-8", errors="replace"),
                    "shape": [int(value) for value in tensor.shape],
                    "graphOutputIndex": graph_outputs.index(tensor_index),
                    "implementation": "vulkan" if is_vulkan_fc else "builtin",
                }
            )

    if not entries:
        raise RuntimeError("No FullyConnected operators were found")
    subgraph.outputs = graph_outputs

    builder = flatbuffers.Builder(max(len(source), 1024))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    report = {
        "input": str(input_path),
        "output": str(output_path),
        "originalOutputCount": len(original_outputs),
        "outputCount": len(graph_outputs),
        "tensors": entries,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--include-vulkan-fc", action="store_true")
    arguments = parser.parse_args()
    expose(
        arguments.input,
        arguments.output,
        arguments.report,
        arguments.include_vulkan_fc,
    )


if __name__ == "__main__":
    main()
