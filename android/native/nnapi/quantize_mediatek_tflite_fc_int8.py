#!/usr/bin/env python3
"""Create calibrated INT8 islands around builtin TFLite FullyConnected ops.

The public graph and MediaTek Vulkan custom-op boundaries remain FLOAT32. Each
builtin FullyConnected becomes:

    FLOAT32 -> QUANTIZE(INT8) -> FullyConnected(INT8) -> DEQUANTIZE -> FLOAT32

Weights use symmetric per-tensor INT8 quantization because Android NNAPI's
quantized FullyConnected contract does not accept per-channel weights on the
MT6878 driver. Biases, when present, use INT32 quantization with
input_scale * weight_scale.
Activation scales come from a calibration model produced by
expose_mediatek_fc_tensors.py and run on the real MT6878 input.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flatbuffers
import numpy as np

try:
    from tensorflow.lite.python import schema_py_generated as schema
except ModuleNotFoundError:
    import schema_py_generated as schema


VULKAN_FULLY_CONNECTED = b"MTKEXT_VULKAN_FULLY_CONNECTED"
VULKAN_FC_INT8_MARKER = b"MTK_QUANTIZED_VULKAN_FC"


def _buffer_bytes(buffer: schema.BufferT) -> bytes:
    if buffer.data is None:
        return b""
    return bytes(buffer.data)


def _activation_parameters(
    minimum: float,
    maximum: float,
    mode: str,
) -> tuple[np.float32, int]:
    magnitude = max(abs(minimum), abs(maximum))
    if not np.isfinite(magnitude) or magnitude <= 0.0:
        return np.float32(1.0), 0
    if mode == "symmetric":
        return np.float32(magnitude / 127.0), 0
    minimum = min(minimum, 0.0)
    maximum = max(maximum, 0.0)
    scale = np.float32((maximum - minimum) / 255.0)
    zero_point = int(np.rint(-128.0 - minimum / float(scale)))
    return scale, int(np.clip(zero_point, -128, 127))


def _quantization(
    scale: np.ndarray | np.float32,
    dimension: int = 0,
    zero_point: np.ndarray | int = 0,
):
    values = np.asarray(scale, dtype=np.float32).reshape(-1)
    zero_points = np.asarray(zero_point, dtype=np.int64).reshape(-1)
    if zero_points.size == 1 and values.size > 1:
        zero_points = np.full(values.size, zero_points[0], dtype=np.int64)
    if zero_points.size != values.size:
        raise RuntimeError("Quantization scale/zero-point lengths do not match")
    params = schema.QuantizationParametersT()
    params.scale = values
    params.zeroPoint = zero_points
    params.quantizedDimension = dimension
    return params


def _operator_code(model: schema.ModelT, builtin: int, version: int) -> int:
    for index, code in enumerate(model.operatorCodes):
        if code.builtinCode == builtin and code.version == version:
            return index
    code = schema.OperatorCodeT()
    code.builtinCode = builtin
    code.deprecatedBuiltinCode = builtin
    code.version = version
    model.operatorCodes.append(code)
    return len(model.operatorCodes) - 1


def _calibration_by_operator(report_path: Path, ranges_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    ranges_json = json.loads(ranges_path.read_text(encoding="utf-8"))
    output_ranges = ranges_json.get("outputRanges")
    if not isinstance(output_ranges, list):
        raise RuntimeError("Calibration result has no outputRanges array")
    by_graph_output = {
        int(item["output"]): (float(item["minimum"]), float(item["maximum"]))
        for item in output_ranges
    }
    by_operator: dict[int, dict[str, object]] = {}
    for item in report["tensors"]:
        operator = int(item["operator"])
        role = str(item["role"])
        graph_output = int(item["graphOutputIndex"])
        if graph_output not in by_graph_output:
            raise RuntimeError(
                f"Calibration result is missing graph output {graph_output}"
            )
        by_operator.setdefault(operator, {})[role] = {
            "tensor": int(item["tensor"]),
            "graphOutputIndex": graph_output,
            "range": by_graph_output[graph_output],
        }
    return by_operator


def _make_activation_tensor(
    source: schema.TensorT,
    name_suffix: bytes,
    scale: np.float32,
    zero_point: int,
) -> schema.TensorT:
    tensor = schema.TensorT()
    tensor.shape = np.asarray(source.shape, dtype=np.int32)
    tensor.type = schema.TensorType.INT8
    tensor.buffer = 0
    tensor.name = (source.name or b"") + name_suffix
    tensor.quantization = _quantization(scale, zero_point=zero_point)
    tensor.isVariable = False
    tensor.shapeSignature = (
        None
        if source.shapeSignature is None
        else np.asarray(source.shapeSignature, dtype=np.int32)
    )
    tensor.hasRank = source.hasRank
    return tensor


def _quantize_weight(
    model: schema.ModelT,
    tensor: schema.TensorT,
) -> tuple[np.ndarray, dict[str, float]]:
    shape = tuple(int(value) for value in tensor.shape)
    if tensor.type != schema.TensorType.FLOAT32 or len(shape) != 2:
        raise RuntimeError(
            f"Expected FLOAT32 rank-2 FC weights, got type={tensor.type}, shape={shape}"
        )
    raw = _buffer_bytes(model.buffers[tensor.buffer])
    expected = int(np.prod(shape, dtype=np.int64)) * 4
    if len(raw) != expected:
        raise RuntimeError(f"Unexpected FC weight bytes: {len(raw)} != {expected}")
    values = np.frombuffer(raw, dtype="<f4").reshape(shape)
    maximum = np.float32(np.max(np.abs(values)))
    scale = np.float32(maximum / np.float32(127.0))
    if scale == 0.0:
        scale = np.float32(1.0)
    scales = np.asarray([scale], dtype=np.float32)
    packed = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    restored = packed.astype(np.float32) * scale
    error = restored - values
    signal_rms = float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))
    error_rms = float(np.sqrt(np.mean(np.square(error, dtype=np.float64))))
    model.buffers[tensor.buffer].data = np.frombuffer(packed.tobytes(), dtype=np.uint8)
    tensor.type = schema.TensorType.INT8
    tensor.quantization = _quantization(scales, dimension=0)
    return scales, {
        "relativeWeightRmse": error_rms / signal_rms if signal_rms else 0.0,
        "maximumWeightAbsoluteError": float(np.max(np.abs(error))),
    }


def _quantize_bias(
    model: schema.ModelT,
    tensor: schema.TensorT,
    scales: np.ndarray,
) -> dict[str, float]:
    shape = tuple(int(value) for value in tensor.shape)
    if tensor.type != schema.TensorType.FLOAT32 or len(shape) != 1:
        raise RuntimeError(
            f"Expected FLOAT32 rank-1 FC bias, got type={tensor.type}, shape={shape}"
        )
    raw = _buffer_bytes(model.buffers[tensor.buffer])
    expected = shape[0] * 4
    if len(raw) != expected or scales.size != 1:
        raise RuntimeError(
            f"Unexpected FC bias: shape={shape}, bytes={len(raw)}, scales={scales.size}"
        )
    values = np.frombuffer(raw, dtype="<f4")
    scale = float(scales[0])
    quantized64 = np.rint(values / scale)
    info = np.iinfo(np.int32)
    packed = np.clip(quantized64, info.min, info.max).astype("<i4")
    restored = packed.astype(np.float64) * scale
    error = restored - values.astype(np.float64)
    model.buffers[tensor.buffer].data = np.frombuffer(packed.tobytes(), dtype=np.uint8)
    tensor.type = schema.TensorType.INT32
    tensor.quantization = _quantization(scales, dimension=0)
    return {
        "maximumBiasAbsoluteError": float(np.max(np.abs(error))),
    }


def quantize(
    input_path: Path,
    output_path: Path,
    calibration_report_path: Path,
    calibration_ranges_path: Path,
    output_report_path: Path | None,
    activation_quantization: str,
    vulkan_fc: str,
    vulkan_activation_quantization: str | None,
) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected one TFLite subgraph")
    subgraph = model.subgraphs[0]
    calibration = _calibration_by_operator(
        calibration_report_path,
        calibration_ranges_path,
    )
    # The vendor TFLite runtime shipped on this MT6878 image only registers
    # QUANTIZE v1. Per-tensor signed INT8 activation conversion is supported by
    # that version; per-channel quantization is confined to FC constants.
    quantize_opcode = _operator_code(model, schema.BuiltinOperator.QUANTIZE, 1)
    dequantize_opcode = _operator_code(model, schema.BuiltinOperator.DEQUANTIZE, 1)
    fully_connected_opcode = _operator_code(
        model,
        schema.BuiltinOperator.FULLY_CONNECTED,
        5,
    )

    rewritten: list[schema.OperatorT] = []
    results: list[dict[str, object]] = []
    quantized_inputs: dict[tuple[int, bytes, int], int] = {}
    converted_vulkan_fc_count = 0
    for operator_index, operator in enumerate(subgraph.operators):
        code = model.operatorCodes[operator.opcodeIndex]
        is_builtin_fc = code.builtinCode == schema.BuiltinOperator.FULLY_CONNECTED
        is_vulkan_fc = (
            code.builtinCode == schema.BuiltinOperator.CUSTOM
            and code.customCode == VULKAN_FULLY_CONNECTED
        )
        should_quantize = (
            (is_builtin_fc and vulkan_fc != "only")
            or (is_vulkan_fc and vulkan_fc in ("include", "only"))
        )
        if not should_quantize:
            rewritten.append(operator)
            continue
        if operator_index not in calibration:
            raise RuntimeError(f"No calibration mapping for FC operator {operator_index}")
        mapping = calibration[operator_index]
        if "input" not in mapping or "output" not in mapping:
            raise RuntimeError(f"Incomplete calibration mapping for FC {operator_index}")

        input_index = int(operator.inputs[0])
        weight_index = int(operator.inputs[1])
        output_index = int(operator.outputs[0])
        if int(mapping["input"]["tensor"]) != input_index:
            raise RuntimeError(f"FC {operator_index} input tensor mapping changed")
        if int(mapping["output"]["tensor"]) != output_index:
            raise RuntimeError(f"FC {operator_index} output tensor mapping changed")

        input_range = mapping["input"]["range"]
        output_range = mapping["output"]["range"]
        quantization_mode = (
            vulkan_activation_quantization
            if is_vulkan_fc and vulkan_activation_quantization is not None
            else activation_quantization
        )
        input_scale, input_zero_point = _activation_parameters(
            *input_range,
            quantization_mode,
        )
        output_scale, output_zero_point = _activation_parameters(
            *output_range,
            quantization_mode,
        )
        input_tensor = subgraph.tensors[input_index]
        output_tensor = subgraph.tensors[output_index]

        input_key = (input_index, input_scale.tobytes(), input_zero_point)
        quantize_operator = None
        quantized_input_index = quantized_inputs.get(input_key)
        if quantized_input_index is None:
            quantized_input_index = len(subgraph.tensors)
            subgraph.tensors.append(
                _make_activation_tensor(
                    input_tensor,
                    b"__calibrated_int8",
                    input_scale,
                    input_zero_point,
                )
            )
            quantized_inputs[input_key] = quantized_input_index
            quantize_operator = schema.OperatorT()
            quantize_operator.opcodeIndex = quantize_opcode
            quantize_operator.inputs = np.asarray([input_index], dtype=np.int32)
            quantize_operator.outputs = np.asarray(
                [quantized_input_index],
                dtype=np.int32,
            )
            quantize_operator.builtinOptionsType = schema.BuiltinOptions.QuantizeOptions
            quantize_operator.builtinOptions = schema.QuantizeOptionsT()
        quantized_output_index = len(subgraph.tensors)
        subgraph.tensors.append(
            _make_activation_tensor(
                output_tensor,
                b"__calibrated_int8",
                output_scale,
                output_zero_point,
            )
        )

        dequantize_operator = schema.OperatorT()
        dequantize_operator.opcodeIndex = dequantize_opcode
        dequantize_operator.inputs = np.asarray([quantized_output_index], dtype=np.int32)
        dequantize_operator.outputs = np.asarray([output_index], dtype=np.int32)
        dequantize_operator.builtinOptionsType = schema.BuiltinOptions.DequantizeOptions
        dequantize_operator.builtinOptions = schema.DequantizeOptionsT()

        weight_scales, error_report = _quantize_weight(
            model,
            subgraph.tensors[weight_index],
        )
        bias_report: dict[str, float] = {}
        bias_index = int(operator.inputs[2]) if len(operator.inputs) >= 3 else -1
        if bias_index >= 0:
            bias_report = _quantize_bias(
                model,
                subgraph.tensors[bias_index],
                weight_scales * input_scale,
            )

        if is_vulkan_fc:
            converted_vulkan_fc_count += 1
            options = schema.FullyConnectedOptionsT()
            options.fusedActivationFunction = schema.ActivationFunctionType.NONE
            options.weightsFormat = schema.FullyConnectedOptionsWeightsFormat.DEFAULT
            options.keepNumDims = True
            operator.opcodeIndex = fully_connected_opcode
            operator.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions
            operator.builtinOptions = options
            operator.customOptions = None

        operator.inputs = np.asarray(operator.inputs, dtype=np.int32).copy()
        operator.outputs = np.asarray(operator.outputs, dtype=np.int32).copy()
        operator.inputs[0] = quantized_input_index
        operator.outputs[0] = quantized_output_index
        if quantize_operator is not None:
            rewritten.append(quantize_operator)
        rewritten.extend((operator, dequantize_operator))
        results.append(
            {
                "operator": operator_index,
                "sourceImplementation": "vulkan" if is_vulkan_fc else "builtin",
                "activationQuantization": quantization_mode,
                "inputTensor": input_index,
                "weightTensor": weight_index,
                "biasTensor": bias_index,
                "outputTensor": output_index,
                "inputRange": list(input_range),
                "outputRange": list(output_range),
                "inputScale": float(input_scale),
                "inputZeroPoint": input_zero_point,
                "outputScale": float(output_scale),
                "outputZeroPoint": output_zero_point,
                "weightChannels": int(subgraph.tensors[weight_index].shape[0]),
                "weightScaleCount": int(weight_scales.size),
                **error_report,
                **bias_report,
            }
        )

    if not results:
        raise RuntimeError("No FullyConnected operators were found")
    subgraph.operators = rewritten
    if converted_vulkan_fc_count:
        description = model.description or b""
        model.description = description + (
            b" " + VULKAN_FC_INT8_MARKER
        ) * converted_vulkan_fc_count

    builder = flatbuffers.Builder(max(len(source), 1024))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "operatorCount": len(results),
        "inputBytes": len(source),
        "outputBytes": output_path.stat().st_size,
        "activationQuantization": activation_quantization,
        "vulkanFullyConnected": vulkan_fc,
        "vulkanActivationQuantization": vulkan_activation_quantization,
        "operators": results,
    }
    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration-report", required=True, type=Path)
    parser.add_argument("--calibration-ranges", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--activation-quantization",
        choices=("asymmetric", "symmetric"),
        default="asymmetric",
    )
    parser.add_argument(
        "--vulkan-fc",
        choices=("exclude", "include", "only"),
        default="exclude",
        help="Also rewrite MTKEXT_VULKAN_FULLY_CONNECTED as builtin INT8 FC",
    )
    parser.add_argument(
        "--vulkan-activation-quantization",
        choices=("asymmetric", "symmetric"),
        help="Optional activation mode used only for the Vulkan FC rewrite",
    )
    arguments = parser.parse_args()
    quantize(
        arguments.input,
        arguments.output,
        arguments.calibration_report,
        arguments.calibration_ranges,
        arguments.report,
        arguments.activation_quantization,
        arguments.vulkan_fc,
        arguments.vulkan_activation_quantization,
    )


if __name__ == "__main__":
    main()
