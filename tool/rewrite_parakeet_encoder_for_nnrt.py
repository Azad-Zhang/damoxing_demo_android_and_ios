#!/usr/bin/env python3
"""Rewrite the fixed-shape Parakeet encoder for HarmonyOS NNRT.

The public NNRT stack on the test HarmonyOS 6 device rejects ONNX
LayerNormalization and Pad.  Equivalent static-shape forms were verified with
MindSpore Lite 2.3 and on-device NNRT probes:

* LayerNormalization -> FP32 ReduceSum/Mul/Pow normalization, cast back to FP16
* all FP16 Conv nodes -> FP32 Conv, cast back to the FP16 encoder trunk
* all FP16 Sigmoid nodes -> FP32 Mul/Exp/Add/Div, cast back to FP16
* depthwise-convolution Pad -> the Conv ``pads`` attribute
* relative-attention Pad/reshape/slice shift -> Reshape + static Gather
* input transpose/unsqueeze -> host-provided ``[1, 1, 2001, 128]`` layout

The input graph must already be the fixed 20-second, fixed-length, constant-
folded FP16 encoder.  Existing external weight data remains external; only the
small FP32 layer-normalization scale/bias copies and static gather indices are
embedded in the rewritten ONNX file.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import BinaryIO

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.utils import Extractor


TIME_STEPS = 251
RELATIVE_WIDTH = 501
HIDDEN_SIZE = 1024
ATTENTION_HEADS = 8


def tensor_external_values(tensor: onnx.TensorProto, base_dir: Path) -> np.ndarray:
    if tensor.data_type != TensorProto.FLOAT16:
        raise RuntimeError(
            f"expected FP16 tensor {tensor.name}, got type {tensor.data_type}"
        )
    metadata = {entry.key: entry.value for entry in tensor.external_data}
    location = metadata.get("location")
    if location is None:
        return numpy_helper.to_array(tensor).astype(np.float32)
    offset = int(metadata.get("offset", "0"))
    length = int(metadata["length"])
    with (base_dir / location).open("rb") as source:
        source.seek(offset)
        payload = source.read(length)
    if len(payload) != length:
        raise RuntimeError(f"short external tensor read for {tensor.name}")
    return np.frombuffer(payload, dtype=np.float16).reshape(tensor.dims).astype(
        np.float32
    )


def relative_shift_indices() -> np.ndarray:
    indices = np.empty((TIME_STEPS, TIME_STEPS), dtype=np.int64)
    padded_width = RELATIVE_WIDTH + 1
    for query in range(TIME_STEPS):
        for key in range(TIME_STEPS):
            padded_index = TIME_STEPS + query * RELATIVE_WIDTH + key
            source_row, padded_column = divmod(padded_index, padded_width)
            if padded_column == 0:
                raise RuntimeError("relative shift unexpectedly needs a zero slot")
            indices[query, key] = (
                source_row * RELATIVE_WIDTH + padded_column - 1
            )
    return indices


def set_ints_attribute(node: onnx.NodeProto, name: str, values: list[int]) -> None:
    for attribute in node.attribute:
        if attribute.name == name:
            del attribute.ints[:]
            attribute.ints.extend(values)
            return
    node.attribute.append(helper.make_attribute(name, values))


def layer_norm_replacement(
    node: onnx.NodeProto,
    initializers: dict[str, onnx.TensorProto],
    base_dir: Path,
    fp32_copies: dict[str, str],
    new_initializers: list[onnx.TensorProto],
) -> list[onnx.NodeProto]:
    if len(node.input) != 3 or len(node.output) != 1:
        raise RuntimeError(f"unexpected LayerNormalization signature: {node.name}")
    attributes = {attribute.name: attribute for attribute in node.attribute}
    axis = attributes.get("axis")
    epsilon = attributes.get("epsilon")
    if axis is None or axis.i != -1:
        raise RuntimeError(f"unexpected LayerNormalization axis: {node.name}")
    if epsilon is None:
        raise RuntimeError(f"missing LayerNormalization epsilon: {node.name}")

    fp32_parameters = []
    for parameter_name in node.input[1:]:
        copied_name = fp32_copies.get(parameter_name)
        if copied_name is None:
            source = initializers[parameter_name]
            values = tensor_external_values(source, base_dir)
            copied_name = f"{parameter_name}/NNRTFp32"
            new_initializers.append(numpy_helper.from_array(values, copied_name))
            fp32_copies[parameter_name] = copied_name
        fp32_parameters.append(copied_name)

    prefix = f"{node.name}/NNRT"
    source = node.input[0]
    output = node.output[0]
    names = {
        key: f"{prefix}/{key}_output_0"
        for key in (
            "ToFp32",
            "Sum",
            "Mean",
            "Centered",
            "Square",
            "VarianceSum",
            "Variance",
            "VarianceEpsilon",
            "InverseStd",
            "Normalized",
            "Scaled",
            "Biased",
        )
    }
    return [
        helper.make_node(
            "Cast", [source], [names["ToFp32"]], name=f"{prefix}/ToFp32", to=TensorProto.FLOAT
        ),
        helper.make_node(
            "ReduceSum",
            [names["ToFp32"], "NNRT/LayerNormAxes"],
            [names["Sum"]],
            name=f"{prefix}/Sum",
            keepdims=1,
        ),
        helper.make_node(
            "Mul",
            [names["Sum"], "NNRT/LayerNormInverseSize"],
            [names["Mean"]],
            name=f"{prefix}/Mean",
        ),
        helper.make_node(
            "Sub",
            [names["ToFp32"], names["Mean"]],
            [names["Centered"]],
            name=f"{prefix}/Centered",
        ),
        helper.make_node(
            "Mul",
            [names["Centered"], names["Centered"]],
            [names["Square"]],
            name=f"{prefix}/Square",
        ),
        helper.make_node(
            "ReduceSum",
            [names["Square"], "NNRT/LayerNormAxes"],
            [names["VarianceSum"]],
            name=f"{prefix}/VarianceSum",
            keepdims=1,
        ),
        helper.make_node(
            "Mul",
            [names["VarianceSum"], "NNRT/LayerNormInverseSize"],
            [names["Variance"]],
            name=f"{prefix}/Variance",
        ),
        helper.make_node(
            "Add",
            [names["Variance"], "NNRT/LayerNormEpsilon"],
            [names["VarianceEpsilon"]],
            name=f"{prefix}/VarianceEpsilon",
        ),
        helper.make_node(
            "Pow",
            [names["VarianceEpsilon"], "NNRT/LayerNormNegativeHalf"],
            [names["InverseStd"]],
            name=f"{prefix}/InverseStd",
        ),
        helper.make_node(
            "Mul",
            [names["Centered"], names["InverseStd"]],
            [names["Normalized"]],
            name=f"{prefix}/Normalized",
        ),
        helper.make_node(
            "Mul",
            [names["Normalized"], fp32_parameters[0]],
            [names["Scaled"]],
            name=f"{prefix}/Scale",
        ),
        helper.make_node(
            "Add",
            [names["Scaled"], fp32_parameters[1]],
            [names["Biased"]],
            name=f"{prefix}/Bias",
        ),
        helper.make_node(
            "Cast",
            [names["Biased"]],
            [output],
            name=f"{prefix}/ToFp16",
            to=TensorProto.FLOAT16,
        ),
    ]


def conv_replacement(
    node: onnx.NodeProto,
    initializers: dict[str, onnx.TensorProto],
    base_dir: Path,
    fp32_copies: dict[str, str],
    new_initializers: list[onnx.TensorProto],
) -> list[onnx.NodeProto]:
    if len(node.input) not in (2, 3) or len(node.output) != 1:
        raise RuntimeError(f"unexpected Conv signature: {node.name}")

    fp32_parameters = []
    for parameter_name in node.input[1:]:
        copied_name = fp32_copies.get(parameter_name)
        if copied_name is None:
            source = initializers[parameter_name]
            values = tensor_external_values(source, base_dir)
            copied_name = f"{parameter_name}/NNRTFp32"
            new_initializers.append(numpy_helper.from_array(values, copied_name))
            fp32_copies[parameter_name] = copied_name
        fp32_parameters.append(copied_name)

    prefix = f"{node.name}/NNRTFp32"
    fp32_input = f"{prefix}/Input_output_0"
    fp32_output = f"{prefix}/Conv_output_0"
    rewritten_conv = copy.deepcopy(node)
    rewritten_conv.name = f"{prefix}/Conv"
    del rewritten_conv.input[:]
    rewritten_conv.input.extend([fp32_input, *fp32_parameters])
    del rewritten_conv.output[:]
    rewritten_conv.output.extend([fp32_output])
    return [
        helper.make_node(
            "Cast",
            [node.input[0]],
            [fp32_input],
            name=f"{prefix}/ToFp32",
            to=TensorProto.FLOAT,
        ),
        rewritten_conv,
        helper.make_node(
            "Cast",
            [fp32_output],
            [node.output[0]],
            name=f"{prefix}/ToFp16",
            to=TensorProto.FLOAT16,
        ),
    ]


def sigmoid_replacement(node: onnx.NodeProto) -> list[onnx.NodeProto]:
    if len(node.input) != 1 or len(node.output) != 1:
        raise RuntimeError(f"unexpected Sigmoid signature: {node.name}")
    prefix = f"{node.name}/NNRTFp32"
    fp32_input = f"{prefix}/Input_output_0"
    negated = f"{prefix}/Negated_output_0"
    exponent = f"{prefix}/Exp_output_0"
    denominator = f"{prefix}/Denominator_output_0"
    fp32_output = f"{prefix}/Div_output_0"
    return [
        helper.make_node(
            "Cast",
            [node.input[0]],
            [fp32_input],
            name=f"{prefix}/ToFp32",
            to=TensorProto.FLOAT,
        ),
        helper.make_node(
            "Mul",
            [fp32_input, "NNRT/SigmoidNegativeOne"],
            [negated],
            name=f"{prefix}/Negate",
        ),
        helper.make_node(
            "Exp",
            [negated],
            [exponent],
            name=f"{prefix}/Exp",
        ),
        helper.make_node(
            "Add",
            [exponent, "NNRT/SigmoidOne"],
            [denominator],
            name=f"{prefix}/Denominator",
        ),
        helper.make_node(
            "Div",
            ["NNRT/SigmoidOne", denominator],
            [fp32_output],
            name=f"{prefix}/Divide",
        ),
        helper.make_node(
            "Cast",
            [fp32_output],
            [node.output[0]],
            name=f"{prefix}/ToFp16",
            to=TensorProto.FLOAT16,
        ),
    ]


def external_fp32_tensor(
    name: str,
    values: np.ndarray,
    data_file: BinaryIO,
    data_location: str,
) -> onnx.TensorProto:
    contiguous = np.ascontiguousarray(values, dtype=np.float32)
    offset = data_file.tell()
    payload = contiguous.tobytes()
    data_file.write(payload)
    tensor = onnx.TensorProto()
    tensor.name = name
    tensor.data_type = TensorProto.FLOAT
    tensor.dims.extend(contiguous.shape)
    tensor.data_location = TensorProto.EXTERNAL
    for key, value in (
        ("location", data_location),
        ("offset", str(offset)),
        ("length", str(len(payload))),
    ):
        entry = tensor.external_data.add()
        entry.key = key
        entry.value = value
    return tensor


def matmul_replacement(
    node: onnx.NodeProto,
    initializers: dict[str, onnx.TensorProto],
    base_dir: Path,
    fp32_copies: dict[str, str],
    new_initializers: list[onnx.TensorProto],
    data_file: BinaryIO,
    data_location: str,
) -> list[onnx.NodeProto]:
    if len(node.input) != 2 or len(node.output) != 1:
        raise RuntimeError(f"unexpected MatMul signature: {node.name}")
    weight_name = node.input[1]
    if weight_name not in initializers:
        raise RuntimeError(f"MatMul has no constant second input: {node.name}")

    copied_name = fp32_copies.get(weight_name)
    if copied_name is None:
        values = tensor_external_values(initializers[weight_name], base_dir)
        copied_name = f"{weight_name}/NNRTFp32"
        new_initializers.append(
            external_fp32_tensor(
                copied_name, values, data_file, data_location
            )
        )
        fp32_copies[weight_name] = copied_name

    prefix = f"{node.name}/NNRTFp32"
    fp32_input = f"{prefix}/Input_output_0"
    fp32_output = f"{prefix}/MatMul_output_0"
    rewritten_matmul = copy.deepcopy(node)
    rewritten_matmul.name = f"{prefix}/MatMul"
    del rewritten_matmul.input[:]
    rewritten_matmul.input.extend([fp32_input, copied_name])
    del rewritten_matmul.output[:]
    rewritten_matmul.output.extend([fp32_output])
    return [
        helper.make_node(
            "Cast",
            [node.input[0]],
            [fp32_input],
            name=f"{prefix}/ToFp32",
            to=TensorProto.FLOAT,
        ),
        rewritten_matmul,
        helper.make_node(
            "Cast",
            [fp32_output],
            [node.output[0]],
            name=f"{prefix}/ToFp16",
            to=TensorProto.FLOAT16,
        ),
    ]


def rewrite(
    model: onnx.ModelProto,
    source_path: Path,
    matmul_external_data: tuple[BinaryIO, str] | None = None,
) -> tuple[int, int, int, int, int, int]:
    nodes = {node.name: node for node in model.graph.node}
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    remove_names: set[str] = set()
    replacements: dict[str, list[onnx.NodeProto]] = {}

    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array([-1], dtype=np.int64), "NNRT/LayerNormAxes"),
            numpy_helper.from_array(
                np.array(1.0 / HIDDEN_SIZE, dtype=np.float32),
                "NNRT/LayerNormInverseSize",
            ),
            numpy_helper.from_array(
                np.array(1e-5, dtype=np.float32), "NNRT/LayerNormEpsilon"
            ),
            numpy_helper.from_array(
                np.array(-0.5, dtype=np.float32), "NNRT/LayerNormNegativeHalf"
            ),
            numpy_helper.from_array(
                np.array(-1.0, dtype=np.float32), "NNRT/SigmoidNegativeOne"
            ),
            numpy_helper.from_array(
                np.array(1.0, dtype=np.float32), "NNRT/SigmoidOne"
            ),
            numpy_helper.from_array(
                np.array(
                    [1, ATTENTION_HEADS, TIME_STEPS * RELATIVE_WIDTH],
                    dtype=np.int64,
                ),
                "NNRT/RelativeShiftFlatShape",
            ),
            numpy_helper.from_array(
                relative_shift_indices(), "NNRT/RelativeShiftIndices"
            ),
        ]
    )

    fp32_copies: dict[str, str] = {}
    new_initializers: list[onnx.TensorProto] = []
    layer_norm_count = 0
    for node in model.graph.node:
        if node.op_type != "LayerNormalization":
            continue
        replacements[node.name] = layer_norm_replacement(
            node,
            initializers,
            source_path.parent,
            fp32_copies,
            new_initializers,
        )
        layer_norm_count += 1
    model.graph.initializer.extend(new_initializers)

    relative_shift_count = 0
    conv_pad_count = 0
    for layer in range(24):
        prefix = f"/layers.{layer}"
        pad_name = f"{prefix}/self_attn/Pad"
        pad = nodes[pad_name]
        final_slice_name = f"{prefix}/self_attn/Slice_3"
        final_slice = nodes[final_slice_name]
        flat_output = f"{prefix}/self_attn/NNRTRelativeShiftFlat_output_0"
        replacements[pad_name] = [
            helper.make_node(
                "Reshape",
                [pad.input[0], "NNRT/RelativeShiftFlatShape"],
                [flat_output],
                name=f"{prefix}/self_attn/NNRTRelativeShiftFlat",
            ),
            helper.make_node(
                "Gather",
                [flat_output, "NNRT/RelativeShiftIndices"],
                [final_slice.output[0]],
                name=f"{prefix}/self_attn/NNRTRelativeShiftGather",
                axis=2,
            ),
        ]
        remove_names.update(
            {
                f"{prefix}/self_attn/Reshape_6",
                f"{prefix}/self_attn/Slice_1",
                f"{prefix}/self_attn/Reshape_7",
                final_slice_name,
            }
        )
        relative_shift_count += 1

        conv_pad_name = f"{prefix}/conv/depthwise_conv/Pad"
        conv_name = f"{prefix}/conv/depthwise_conv/Conv"
        conv_pad = nodes[conv_pad_name]
        conv = nodes[conv_name]
        if conv.input[0] != conv_pad.output[0]:
            raise RuntimeError(f"unexpected depthwise Conv input in layer {layer}")
        conv.input[0] = conv_pad.input[0]
        set_ints_attribute(conv, "pads", [4, 4])
        remove_names.add(conv_pad_name)
        conv_pad_count += 1

    conv_fp32_copies: dict[str, str] = {}
    conv_initializers: list[onnx.TensorProto] = []
    conv_count = 0
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        replacements[node.name] = conv_replacement(
            node,
            initializers,
            source_path.parent,
            conv_fp32_copies,
            conv_initializers,
        )
        conv_count += 1
    model.graph.initializer.extend(conv_initializers)

    sigmoid_count = 0
    for node in model.graph.node:
        if node.op_type != "Sigmoid":
            continue
        replacements[node.name] = sigmoid_replacement(node)
        sigmoid_count += 1

    matmul_count = 0
    if matmul_external_data is not None:
        data_file, data_location = matmul_external_data
        matmul_fp32_copies: dict[str, str] = {}
        matmul_initializers: list[onnx.TensorProto] = []
        for node in model.graph.node:
            if node.op_type != "MatMul" or node.input[1] not in initializers:
                continue
            replacements[node.name] = matmul_replacement(
                node,
                initializers,
                source_path.parent,
                matmul_fp32_copies,
                matmul_initializers,
                data_file,
                data_location,
            )
            matmul_count += 1
        model.graph.initializer.extend(matmul_initializers)

    first_conv_name = "/pre_encode/conv/conv.0/Conv"
    first_conv_nodes = replacements[first_conv_name]
    if [node.op_type for node in first_conv_nodes] != ["Cast", "Conv", "Cast"]:
        raise RuntimeError("unexpected first convolution replacement")
    first_conv_nodes[1].input[0] = "audio_signal"
    replacements[first_conv_name] = first_conv_nodes[1:]
    remove_names.update({"graph_input_cast0", "/Transpose", "/pre_encode/Unsqueeze"})

    audio_input = next(
        value for value in model.graph.input if value.name == "audio_signal"
    )
    audio_type = audio_input.type.tensor_type
    audio_type.elem_type = TensorProto.FLOAT
    del audio_type.shape.dim[:]
    for dimension in (1, 1, 2001, 128):
        audio_type.shape.dim.add().dim_value = dimension

    rewritten_nodes: list[onnx.NodeProto] = []
    for node in model.graph.node:
        replacement = replacements.get(node.name)
        if replacement is not None:
            rewritten_nodes.extend(replacement)
        elif node.name not in remove_names:
            rewritten_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    input_names = [value.name for value in model.graph.input]
    output_names = [value.name for value in model.graph.output]
    extracted = Extractor(model).extract_model(input_names, output_names)
    del extracted.graph.value_info[:]
    inferred = onnx.shape_inference.infer_shapes(
        extracted, strict_mode=False, data_prop=False
    )
    model.CopyFrom(inferred)
    return (
        layer_norm_count,
        relative_shift_count,
        conv_pad_count,
        conv_count,
        sigmoid_count,
        matmul_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fp32-matmul-data",
        type=Path,
        help="rewrite constant-weight MatMul nodes to FP32 and store their "
        "weights in this external data file",
    )
    args = parser.parse_args()

    model = onnx.load(args.input, load_external_data=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.fp32_matmul_data is None:
        counts = rewrite(model, args.input)
    else:
        if args.fp32_matmul_data.parent.resolve() != args.output.parent.resolve():
            raise RuntimeError("FP32 MatMul data file must be beside the output ONNX")
        args.fp32_matmul_data.parent.mkdir(parents=True, exist_ok=True)
        with args.fp32_matmul_data.open("wb") as data_file:
            counts = rewrite(
                model,
                args.input,
                (data_file, args.fp32_matmul_data.name),
            )
    expected_matmuls = 217 if args.fp32_matmul_data is not None else 0
    if counts != (120, 24, 24, 77, 96, expected_matmuls):
        raise RuntimeError(f"unexpected rewrite counts: {counts}")
    onnx.save_model(model, args.output)
    onnx.checker.check_model(args.output, full_check=True)
    print(
        f"rewrote {counts[0]} LayerNormalization nodes, {counts[1]} relative "
        f"shifts, {counts[2]} convolution Pads, and {counts[3]} FP32 "
        f"convolutions, {counts[4]} FP32 sigmoid decompositions, and "
        f"{counts[5]} FP32 constant-weight MatMuls; wrote {args.output}"
    )


if __name__ == "__main__":
    main()
