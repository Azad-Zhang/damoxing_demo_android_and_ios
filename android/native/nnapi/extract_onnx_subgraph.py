#!/usr/bin/env python3
"""Extract a named ONNX subgraph without modifying the source model."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from onnx.external_data_helper import load_external_data_for_model


class ExtractorWithoutShapeInference(onnx.utils.Extractor):
    """Reuse ONNX extraction after shape inference has already run safely."""

    def __init__(self, model: onnx.ModelProto) -> None:
        self.model = model
        self.graph = model.graph
        self.initializers = self._build_name2obj_dict(self.graph.initializer)
        self.value_infos = self._build_name2obj_dict(self.graph.value_info)
        self.value_infos.update(self._build_name2obj_dict(self.graph.input))
        self.value_infos.update(self._build_name2obj_dict(self.graph.output))
        self.outmap = self._build_output_dict(self.graph)


def parse_input_shape(value: str) -> tuple[str, list[int]]:
    name, separator, dimensions = value.partition("=")
    if not separator or not name or not dimensions:
        raise argparse.ArgumentTypeError("expected NAME=DIM,DIM,...")
    try:
        shape = [int(dimension) for dimension in dimensions.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape dimensions must be integers") from error
    if not shape or any(dimension <= 0 for dimension in shape):
        raise argparse.ArgumentTypeError("shape dimensions must be positive")
    return name, shape


def parse_integer_constant(value: str) -> tuple[str, list[int]]:
    name, separator, values = value.partition("=")
    if not separator or not name or not values:
        raise argparse.ArgumentTypeError("expected NAME=VALUE,VALUE,...")
    try:
        return name, [int(item) for item in values.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("constant values must be integers") from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--outputs", nargs="+", required=True)
    parser.add_argument("--input-shape", action="append", type=parse_input_shape, default=[])
    parser.add_argument(
        "--int64-constant",
        action="append",
        type=parse_integer_constant,
        default=[],
    )
    parser.add_argument(
        "--int32-constant",
        action="append",
        type=parse_integer_constant,
        default=[],
    )
    parser.add_argument("--ort-optimize-basic", action="store_true")
    parser.add_argument("--prune-unused-inputs", action="store_true")
    parser.add_argument("--single-input-name")
    arguments = parser.parse_args()

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(arguments.input, load_external_data=False)
    constants = [
        (name, values, TensorProto.INT64)
        for name, values in arguments.int64_constant
    ] + [
        (name, values, TensorProto.INT32)
        for name, values in arguments.int32_constant
    ]
    frozen_names = {name for name, _, _ in constants}
    if frozen_names:
        runtime_inputs = [value for value in model.graph.input if value.name not in frozen_names]
        del model.graph.input[:]
        model.graph.input.extend(runtime_inputs)
        for name, values, data_type in constants:
            model.graph.initializer.append(
                helper.make_tensor(name, data_type, [len(values)], values),
            )
    known_values = {
        value.name: value
        for values in (model.graph.input, model.graph.output, model.graph.value_info)
        for value in values
    }
    for name, shape in arguments.input_shape:
        value = known_values.get(name)
        if value is None:
            value = helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            model.graph.value_info.append(value)
            known_values[name] = value
        dimensions = value.type.tensor_type.shape.dim
        del dimensions[:]
        for size in shape:
            dimensions.add().dim_value = size
    model = onnx.shape_inference.infer_shapes(model)
    extracted = ExtractorWithoutShapeInference(model).extract_model(
        arguments.inputs,
        arguments.outputs,
    )
    load_external_data_for_model(extracted, str(arguments.input.parent))
    onnx.checker.check_model(extracted)
    if arguments.ort_optimize_basic:
        unoptimized_path = arguments.output.with_suffix(".unoptimized.onnx")
        onnx.save(extracted, unoptimized_path)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(arguments.output)
        ort.InferenceSession(
            str(unoptimized_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        unoptimized_path.unlink()
    else:
        onnx.save(extracted, arguments.output)
    if arguments.prune_unused_inputs or arguments.single_input_name:
        optimized = onnx.load(arguments.output)
        used_inputs = {name for node in optimized.graph.node for name in node.input}
        runtime_inputs = [
            value for value in optimized.graph.input if value.name in used_inputs
        ]
        if arguments.single_input_name:
            if len(runtime_inputs) != 1:
                raise RuntimeError(
                    "--single-input-name requires exactly one used runtime input",
                )
            old_name = runtime_inputs[0].name
            runtime_inputs[0].name = arguments.single_input_name
            for node in optimized.graph.node:
                for index, name in enumerate(node.input):
                    if name == old_name:
                        node.input[index] = arguments.single_input_name
            for value in optimized.graph.value_info:
                if value.name == old_name:
                    value.name = arguments.single_input_name
        del optimized.graph.input[:]
        optimized.graph.input.extend(runtime_inputs)
        onnx.checker.check_model(optimized)
        onnx.save(optimized, arguments.output)
    print(f"Extracted {arguments.output}")


if __name__ == "__main__":
    main()
