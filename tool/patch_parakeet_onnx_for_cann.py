#!/usr/bin/env python3
"""Patch the Parakeet encoder ONNX graph for HarmonyOS acceleration tools.

OMG 6.0.1 rejects the exported mask comparison because its two dynamic
integer branches are inferred with different widths.  The values are frame
indices (at most a few thousand), so explicitly normalizing both Less inputs
to INT32 is lossless and keeps the rest of the graph unchanged.

DOPT 6.0.1 also performs constant folding before applying its command-line
input shape.  ``--static-20s`` therefore writes the fixed benchmark input
shapes into the ONNX graph itself.

MindSpore Lite 2.10's CPU Where kernel does not broadcast a condition when it
has the same rank as the data tensors but a singleton attention-head or
convolution-channel dimension.  Explicitly expanding every three-input Where
condition preserves the ONNX semantics and makes the converted portable model
executable.

MindSpore Lite 2.3 rejects the exported INT32-to-BOOL mask Cast and also
mis-handles redundant BOOL-to-BOOL Cast nodes.  Express the real integer mask
conversion as ``Not(Equal(x, 0))`` and remove the remaining identity casts for
models targeting the HarmonyOS 6.0 runtime bundled on the test device.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


STATIC_ENCODER_SHAPES = {
    "audio_signal": [1, 128, 2001],
    "length": [1],
}


def patch_less_inputs(model: onnx.ModelProto) -> int:
    patched = 0
    for index, node in list(enumerate(model.graph.node)):
        if node.op_type != "Less" or node.name != "/Less":
            continue

        cast_nodes = []
        cast_outputs = []
        for input_index, input_name in enumerate(node.input):
            output_name = f"{input_name}_cann_int32"
            cast_nodes.append(
                helper.make_node(
                    "Cast",
                    [input_name],
                    [output_name],
                    name=f"/CANN/LessInput{input_index}ToInt32",
                    to=TensorProto.INT32,
                )
            )
            cast_outputs.append(output_name)

        del node.input[:]
        node.input.extend(cast_outputs)
        for offset, cast_node in enumerate(cast_nodes):
            model.graph.node.insert(index + offset, cast_node)
        patched += 1

    return patched


def set_static_encoder_inputs(model: onnx.ModelProto) -> int:
    patched = 0
    for value_info in model.graph.input:
        shape = STATIC_ENCODER_SHAPES.get(value_info.name)
        if shape is None:
            continue
        dims = value_info.type.tensor_type.shape.dim
        if len(dims) != len(shape):
            raise RuntimeError(
                f"unexpected rank for {value_info.name}: {len(dims)}"
            )
        for dim, value in zip(dims, shape):
            dim.ClearField("dim_param")
            dim.dim_value = value
        patched += 1
    return patched


def expand_where_conditions(model: onnx.ModelProto) -> int:
    patched = 0
    for index in range(len(model.graph.node) - 1, -1, -1):
        node = model.graph.node[index]
        if node.op_type != "Where" or len(node.input) != 3:
            continue

        condition_name = node.input[0]
        data_name = node.input[2]
        prefix = f"{node.name}/PortableCondition"
        if condition_name == f"{prefix}Expand_output_0":
            continue
        shape_output = f"{prefix}Shape_output_0"
        expand_output = f"{prefix}Expand_output_0"
        shape_node = helper.make_node(
            "Shape",
            [data_name],
            [shape_output],
            name=f"{prefix}Shape",
        )
        expand_node = helper.make_node(
            "Expand",
            [condition_name, shape_output],
            [expand_output],
            name=f"{prefix}Expand",
        )
        node.input[0] = expand_output
        model.graph.node.insert(index, shape_node)
        model.graph.node.insert(index + 1, expand_node)
        patched += 1

    return patched


def remove_redundant_bool_casts(model: onnx.ModelProto) -> int:
    tensor_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (
            list(model.graph.input)
            + list(model.graph.value_info)
            + list(model.graph.output)
        )
        if value.type.HasField("tensor_type")
    }
    replacements: dict[str, str] = {}
    kept_nodes = []
    removed = 0
    for node in model.graph.node:
        for index, input_name in enumerate(node.input):
            while input_name in replacements:
                input_name = replacements[input_name]
            node.input[index] = input_name

        cast_type = next(
            (
                attribute.i
                for attribute in node.attribute
                if attribute.name == "to"
            ),
            None,
        )
        if (
            node.op_type == "Cast"
            and len(node.input) == 1
            and len(node.output) == 1
            and cast_type == TensorProto.BOOL
            and tensor_types.get(node.input[0]) == TensorProto.BOOL
        ):
            replacements[node.output[0]] = node.input[0]
            removed += 1
            continue
        kept_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)
    for output in model.graph.output:
        while output.name in replacements:
            output.name = replacements[output.name]
    return removed


def replace_int32_mask_cast(model: onnx.ModelProto) -> int:
    """Replace the one real INT32-to-BOOL mask cast unsupported by Lite 2.3."""
    replaced = 0
    rewritten_nodes = []
    for node in model.graph.node:
        cast_type = next(
            (
                attribute.i
                for attribute in node.attribute
                if attribute.name == "to"
            ),
            None,
        )
        if node.name != "/Cast_4" or node.op_type != "Cast":
            rewritten_nodes.append(node)
            continue
        if cast_type != TensorProto.BOOL or len(node.input) != 1 or len(node.output) != 1:
            raise RuntimeError("unexpected /Cast_4 signature")

        zero_name = f"{node.name}/Int32Zero_output_0"
        is_zero_name = f"{node.name}/IsZero_output_0"
        rewritten_nodes.extend(
            [
                helper.make_node(
                    "Constant",
                    [],
                    [zero_name],
                    name=f"{node.name}/Int32Zero",
                    value=helper.make_tensor(
                        name=f"{node.name}/Int32ZeroValue",
                        data_type=TensorProto.INT32,
                        dims=[],
                        vals=[0],
                    ),
                ),
                helper.make_node(
                    "Equal",
                    [node.input[0], zero_name],
                    [is_zero_name],
                    name=f"{node.name}/IsZero",
                ),
                helper.make_node(
                    "Not",
                    [is_zero_name],
                    [node.output[0]],
                    name=f"{node.name}/NonZeroToBool",
                ),
            ]
        )
        replaced += 1

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)
    return replaced


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--static-20s", action="store_true")
    args = parser.parse_args()

    model = onnx.load(args.input, load_external_data=False)
    patched = patch_less_inputs(model)
    if patched != 1:
        raise RuntimeError(f"expected exactly one /Less node, patched {patched}")

    expanded_where = expand_where_conditions(model)
    if expanded_where == 0:
        raise RuntimeError("expected at least one three-input Where node")
    replaced_int_mask_casts = replace_int32_mask_cast(model)
    if replaced_int_mask_casts != 1:
        raise RuntimeError(
            "expected exactly one INT32 mask Cast, replaced "
            f"{replaced_int_mask_casts}"
        )
    removed_bool_casts = remove_redundant_bool_casts(model)
    if removed_bool_casts == 0:
        raise RuntimeError("expected at least one redundant BOOL Cast node")

    static_inputs = 0
    if args.static_20s:
        static_inputs = set_static_encoder_inputs(model)
        if static_inputs != len(STATIC_ENCODER_SHAPES):
            raise RuntimeError(
                f"expected {len(STATIC_ENCODER_SHAPES)} encoder inputs, "
                f"patched {static_inputs}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, args.output)
    # Validate by path so ONNX can resolve the unchanged external weight file
    # relative to the rewritten graph.
    onnx.checker.check_model(args.output, full_check=False)
    print(
        f"patched {patched} Less node, expanded {expanded_where} "
        f"Where conditions, replaced {replaced_int_mask_casts} INT32 mask "
        f"Cast, removed {removed_bool_casts} BOOL Casts, and "
        f"patched {static_inputs} static inputs; "
        f"wrote {args.output}"
    )


if __name__ == "__main__":
    main()
