#!/usr/bin/env python3
"""Build a real Parakeet FFN projection probe for MindSpore Lite quantization.

MindSpore Lite's Kirin full quantizer accepts FullConnection but not MatMul.
The Parakeet encoder exports its linear layers as rank-3 MatMul operations, so
this probe rewrites one real 1024 -> 4096 projection as the equivalent:

    Reshape([1, 251, 1024] -> [251, 1024])
    Gemm([251, 1024] @ [1024, 4096])
    Reshape([251, 4096] -> [1, 251, 4096])

The source probe must contain exactly one MatMul and its real FP32 weight.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


INPUT_SHAPE = (1, 251, 1024)
FLAT_INPUT_SHAPE = (251, 1024)
OUTPUT_SHAPE = (1, 251, 4096)


def build(source_path: Path, output_path: Path) -> None:
    source = onnx.load(source_path)
    matmuls = [node for node in source.graph.node if node.op_type == "MatMul"]
    if len(matmuls) != 1:
        raise RuntimeError(f"expected one MatMul, found {len(matmuls)}")

    matmul = matmuls[0]
    initializers = {tensor.name: tensor for tensor in source.graph.initializer}
    weight = initializers.get(matmul.input[1])
    if weight is None:
        raise RuntimeError(f"missing MatMul weight {matmul.input[1]}")
    if tuple(weight.dims) != (1024, 4096):
        raise RuntimeError(f"unexpected weight shape {tuple(weight.dims)}")
    if weight.data_type != TensorProto.FLOAT:
        raise RuntimeError(f"expected FP32 weight, got type {weight.data_type}")

    input_name = "x"
    flat_input = "x_flat"
    flat_output = "y_flat"
    output_name = "y"
    weight_name = "ffn_linear1_weight"
    input_shape_name = "ffn_input_shape"
    output_shape_name = "ffn_output_shape"

    graph = helper.make_graph(
        [
            helper.make_node(
                "Reshape",
                [input_name, input_shape_name],
                [flat_input],
                name="FFN/Flatten",
            ),
            helper.make_node(
                "Gemm",
                [flat_input, weight_name],
                [flat_output],
                name="FFN/FullConnection",
                alpha=1.0,
                beta=1.0,
                transA=0,
                transB=0,
            ),
            helper.make_node(
                "Reshape",
                [flat_output, output_shape_name],
                [output_name],
                name="FFN/RestoreShape",
            ),
        ],
        "parakeet_ffn_fullconnection_quant_probe",
        [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, INPUT_SHAPE)],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, OUTPUT_SHAPE)],
        [
            numpy_helper.from_array(
                numpy_helper.to_array(weight).copy(), weight_name
            ),
            numpy_helper.from_array(
                np.array(FLAT_INPUT_SHAPE, dtype=np.int64),
                input_shape_name,
            ),
            numpy_helper.from_array(
                np.array(OUTPUT_SHAPE, dtype=np.int64),
                output_shape_name,
            ),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="parakeet-nnrt-quant-probe",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
