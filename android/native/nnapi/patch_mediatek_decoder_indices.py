#!/usr/bin/env python3
"""Remove onnx2tf's negative-index guard from the TDT decoder embedding.

The decoder only accepts vocabulary IDs in [0, 1024]. onnx2tf nevertheless
emits LESS -> CAST -> MUL -> ADD before GATHER to emulate ONNX negative index
wrapping. MT6878 does not delegate that integer guard, so bypass it with the
already validated non-negative token input.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema


def patch(input_path: Path, output_path: Path) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected one TFLite subgraph")
    subgraph = model.subgraphs[0]

    builtin = {
        index: code.builtinCode for index, code in enumerate(model.operatorCodes)
    }
    graph_inputs = set(int(index) for index in subgraph.inputs)
    operators_by_output = {
        int(output): operator
        for operator in subgraph.operators
        for output in operator.outputs
        if output >= 0
    }

    gather = next(
        (
            operator
            for operator in subgraph.operators
            if builtin[operator.opcodeIndex] == schema.BuiltinOperator.GATHER
        ),
        None,
    )
    if gather is None or len(gather.inputs) < 2:
        raise RuntimeError("Decoder embedding GATHER was not found")

    add = operators_by_output.get(int(gather.inputs[1]))
    if add is None or builtin[add.opcodeIndex] != schema.BuiltinOperator.ADD:
        raise RuntimeError("Expected ADD immediately before decoder GATHER")
    token_inputs = [int(index) for index in add.inputs if int(index) in graph_inputs]
    if len(token_inputs) != 1:
        raise RuntimeError("Could not identify the decoder token input")
    token_input = token_inputs[0]

    removable = {id(add)}
    frontier = [int(index) for index in add.inputs if int(index) != token_input]
    expected = [
        schema.BuiltinOperator.MUL,
        schema.BuiltinOperator.CAST,
        schema.BuiltinOperator.LESS,
    ]
    for expected_code in expected:
        if len(frontier) != 1:
            raise RuntimeError("Unexpected negative-index guard topology")
        operator = operators_by_output.get(frontier.pop())
        if operator is None or builtin[operator.opcodeIndex] != expected_code:
            raise RuntimeError("Unexpected negative-index guard operator")
        removable.add(id(operator))
        if expected_code == schema.BuiltinOperator.LESS:
            if token_input not in [int(index) for index in operator.inputs]:
                raise RuntimeError("LESS does not consume the decoder token input")
        else:
            produced = set(int(index) for index in operator.outputs)
            frontier.extend(
                int(index) for index in operator.inputs if int(index) in operators_by_output
                or int(index) in produced
            )
            if not frontier:
                frontier.extend(
                    int(index)
                    for index in operator.inputs
                    if int(index) in operators_by_output
                )

    gather.inputs = np.asarray(gather.inputs, dtype=np.int32).copy()
    gather.inputs[1] = token_input
    subgraph.operators = [
        operator for operator in subgraph.operators if id(operator) not in removable
    ]

    builder = flatbuffers.Builder(len(source))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(f"Removed the decoder negative-index guard in {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
