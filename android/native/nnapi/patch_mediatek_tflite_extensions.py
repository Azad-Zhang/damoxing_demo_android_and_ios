#!/usr/bin/env python3
"""Replace standard TFLite BatchMatMul with MediaTek's delegated extension."""

from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers
from tensorflow.lite.python import schema_py_generated as schema


MEDIA_TEK_BATCH_MATMUL = b"MTKEXT_BATCH_MATMUL"


def make_options(adj_x: bool, adj_y: bool) -> np.ndarray:
    builder = flexbuffers.Builder()
    with builder.Map():
        builder.Bool("adj_x", adj_x)
        builder.Bool("adj_y", adj_y)
    return np.frombuffer(bytes(builder.Finish()), dtype=np.uint8)


def patch(input_path: Path, output_path: Path) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    batch_matmul_opcodes = {
        index
        for index, code in enumerate(model.operatorCodes)
        if code.builtinCode == schema.BuiltinOperator.BATCH_MATMUL
    }
    if not batch_matmul_opcodes:
        raise RuntimeError("No TFLite BatchMatMul opcode was found")

    changed = 0
    for subgraph in model.subgraphs:
        for operator in subgraph.operators:
            if operator.opcodeIndex not in batch_matmul_opcodes:
                continue
            options = operator.builtinOptions
            if options is None:
                raise RuntimeError("BatchMatMul operator has no builtin options")
            operator.customOptions = make_options(options.adjX, options.adjY)
            operator.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
            operator.builtinOptionsType = schema.BuiltinOptions.NONE
            operator.builtinOptions = None
            changed += 1

    for index in batch_matmul_opcodes:
        code = model.operatorCodes[index]
        code.builtinCode = schema.BuiltinOperator.CUSTOM
        code.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
        code.customCode = MEDIA_TEK_BATCH_MATMUL

    builder = flatbuffers.Builder(len(source))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(f"Replaced {changed} BatchMatMul operators with MTKEXT_BATCH_MATMUL in {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
