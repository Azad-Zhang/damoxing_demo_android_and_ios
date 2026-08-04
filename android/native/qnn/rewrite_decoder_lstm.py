#!/usr/bin/env python3
"""Expand single-step ONNX LSTM nodes into primitive tensor operations.

QAIRT 2.47 cannot expand the Parakeet decoder's LSTM nodes because the
initial-state Slice tensors acquire an internal ``.nontrivial`` suffix.  The
HTP LSTM implementation also produces recurrent states that diverge from the
ONNX model.  This rewrite keeps the public model inputs and outputs unchanged
while replacing each forward, single-direction LSTM with explicit IOFC gates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _attribute(node: onnx.NodeProto, name: str, default: object) -> object:
    for attribute in node.attribute:
        if attribute.name == name:
            return helper.get_attribute_value(attribute)
    return default


def _expand_lstm(
    node: onnx.NodeProto,
    initializers: dict[str, onnx.TensorProto],
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    hidden_size = int(_attribute(node, "hidden_size", 0))
    direction = _attribute(node, "direction", b"forward")
    input_forget = int(_attribute(node, "input_forget", 0))
    activations = _attribute(node, "activations", [])

    if hidden_size <= 0:
        raise ValueError(f"{node.name}: missing hidden_size")
    if direction not in (b"forward", "forward"):
        raise ValueError(f"{node.name}: only forward LSTM is supported")
    if input_forget != 0:
        raise ValueError(f"{node.name}: input_forget=1 is not supported")
    if activations and list(activations) != [b"Sigmoid", b"Tanh", b"Tanh"]:
        raise ValueError(f"{node.name}: non-default activations are not supported")
    if len(node.input) < 7 or not node.input[5] or not node.input[6]:
        raise ValueError(f"{node.name}: initial hidden and cell states are required")

    x_name, w_name, r_name, b_name = node.input[:4]
    h0_name, c0_name = node.input[5:7]
    if w_name not in initializers or r_name not in initializers:
        raise ValueError(f"{node.name}: W and R must be initializers")

    w = numpy_helper.to_array(initializers[w_name])
    r = numpy_helper.to_array(initializers[r_name])
    if w.shape[0] != 1 or r.shape[0] != 1:
        raise ValueError(f"{node.name}: only one direction is supported")
    if w.shape[1] != 4 * hidden_size or r.shape[1:] != (4 * hidden_size, hidden_size):
        raise ValueError(f"{node.name}: unexpected W/R shapes {w.shape} and {r.shape}")

    if b_name:
        if b_name not in initializers:
            raise ValueError(f"{node.name}: B must be an initializer")
        bias = numpy_helper.to_array(initializers[b_name])[0]
        bias = bias[: 4 * hidden_size] + bias[4 * hidden_size :]
    else:
        bias = np.zeros(4 * hidden_size, dtype=w.dtype)

    prefix = node.name or node.output[0]
    safe_prefix = prefix.replace("/", "_").replace(":", "_")
    wt_name = f"{safe_prefix}_expanded_WT"
    rt_name = f"{safe_prefix}_expanded_RT"
    bias_name = f"{safe_prefix}_expanded_B"
    split_name = f"{safe_prefix}_expanded_split"
    axes_name = f"{safe_prefix}_expanded_unsqueeze_axes"

    new_initializers = [
        numpy_helper.from_array(np.ascontiguousarray(w[0].T), wt_name),
        numpy_helper.from_array(np.ascontiguousarray(r[0].T), rt_name),
        numpy_helper.from_array(np.ascontiguousarray(bias), bias_name),
        numpy_helper.from_array(np.asarray([hidden_size] * 4, dtype=np.int64), split_name),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), axes_name),
    ]

    x_projection = f"{prefix}/expanded_x_projection"
    h_projection = f"{prefix}/expanded_h_projection"
    gates_sum = f"{prefix}/expanded_gates_sum"
    gates = f"{prefix}/expanded_gates"
    gate_i = f"{prefix}/expanded_gate_i"
    gate_o = f"{prefix}/expanded_gate_o"
    gate_f = f"{prefix}/expanded_gate_f"
    gate_c = f"{prefix}/expanded_gate_c"
    act_i = f"{prefix}/expanded_i"
    act_o = f"{prefix}/expanded_o"
    act_f = f"{prefix}/expanded_f"
    act_c = f"{prefix}/expanded_c_tilde"
    forget_cell = f"{prefix}/expanded_forget_cell"
    input_cell = f"{prefix}/expanded_input_cell"
    cell = f"{prefix}/expanded_cell"
    cell_tanh = f"{prefix}/expanded_cell_tanh"
    hidden = f"{prefix}/expanded_hidden"

    nodes = [
        helper.make_node("MatMul", [x_name, wt_name], [x_projection], name=f"{prefix}/expanded_x_matmul"),
        helper.make_node("MatMul", [h0_name, rt_name], [h_projection], name=f"{prefix}/expanded_h_matmul"),
        helper.make_node("Add", [x_projection, h_projection], [gates_sum], name=f"{prefix}/expanded_projection_add"),
        helper.make_node("Add", [gates_sum, bias_name], [gates], name=f"{prefix}/expanded_bias_add"),
        helper.make_node(
            "Split",
            [gates, split_name],
            [gate_i, gate_o, gate_f, gate_c],
            name=f"{prefix}/expanded_iofc_split",
            axis=-1,
        ),
        helper.make_node("Sigmoid", [gate_i], [act_i], name=f"{prefix}/expanded_i_sigmoid"),
        helper.make_node("Sigmoid", [gate_o], [act_o], name=f"{prefix}/expanded_o_sigmoid"),
        helper.make_node("Sigmoid", [gate_f], [act_f], name=f"{prefix}/expanded_f_sigmoid"),
        helper.make_node("Tanh", [gate_c], [act_c], name=f"{prefix}/expanded_c_tanh"),
        helper.make_node("Mul", [act_f, c0_name], [forget_cell], name=f"{prefix}/expanded_forget_mul"),
        helper.make_node("Mul", [act_i, act_c], [input_cell], name=f"{prefix}/expanded_input_mul"),
        helper.make_node("Add", [forget_cell, input_cell], [cell], name=f"{prefix}/expanded_cell_add"),
        helper.make_node("Tanh", [cell], [cell_tanh], name=f"{prefix}/expanded_state_tanh"),
        helper.make_node("Mul", [act_o, cell_tanh], [hidden], name=f"{prefix}/expanded_hidden_mul"),
        helper.make_node("Unsqueeze", [hidden, axes_name], [node.output[0]], name=f"{prefix}/expanded_y"),
        helper.make_node("Identity", [hidden], [node.output[1]], name=f"{prefix}/expanded_y_h"),
        helper.make_node("Identity", [cell], [node.output[2]], name=f"{prefix}/expanded_y_c"),
    ]
    return nodes, new_initializers


def rewrite(input_path: Path, output_path: Path) -> None:
    model = onnx.load(input_path)
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    nodes: list[onnx.NodeProto] = []
    added_initializers: list[onnx.TensorProto] = []
    expanded = 0

    for node in model.graph.node:
        if node.op_type != "LSTM":
            nodes.append(node)
            continue
        replacement, replacement_initializers = _expand_lstm(node, initializers)
        nodes.extend(replacement)
        added_initializers.extend(replacement_initializers)
        expanded += 1

    if expanded == 0:
        raise ValueError("No LSTM nodes found")

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(added_initializers)
    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output_path)
    print(f"Expanded {expanded} LSTM nodes into {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rewrite(args.input, args.output)


if __name__ == "__main__":
    main()
