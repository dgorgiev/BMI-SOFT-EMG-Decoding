"""Export an integer-input CNN and prepare raw ADC replay cases for Cube AI."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .create_stm32_validation_data import create_validation_data
from .prepare_cube_ai_deployment import (
    ARTIFACTS,
    DEFAULT_CHECKPOINT,
    DEFAULT_MODEL_DIR,
    quantization,
    validate_stage,
)

ADC_MIDPOINT = 2048
ADC_LEVELS = 2 * ADC_MIDPOINT
CNN_NAME = "emg_cnn_int8"
GRU_NAME = "emg_gru_int8"


def export_cnn(source: Path, destination: Path) -> None:
    """Expose quantization at the input and make channel mixing a 1x1 convolution."""
    model = onnx.load(source)
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    first_conv = nodes["/block1/block1.0/Conv"]
    quantizer = nodes["/Unsqueeze_output_0_QuantizeLinear"]
    dequantizer = nodes["/Unsqueeze_output_0_DequantizeLinear"]
    initializer = next(
        item
        for item in graph.initializer
        if item.name == "model.block1.0.weight_quantized"
    )
    weights = numpy_helper.to_array(initializer)
    if weights.shape != (32, 1, 1, 8):
        raise ValueError("Expected the existing 8-channel CNN mixing weights")
    initializer.CopyFrom(
        numpy_helper.from_array(weights.transpose(0, 3, 2, 1).copy(), initializer.name)
    )
    next(attr for attr in first_conv.attribute if attr.name == "kernel_shape").ints[
        :
    ] = [1, 1]
    graph.input[0].CopyFrom(
        helper.make_tensor_value_info("window", TensorProto.FLOAT, [1, 8, 400, 1])
    )
    quantizer.input[0] = "window"
    for name in ("/Transpose", "/Unsqueeze", "/Constant"):
        graph.node.remove(nodes[name])
    assert first_conv.input[0] == dequantizer.output[0]
    del graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)


def generate_cnn(stedgeai: str, model: Path, app: Path, scratch: Path) -> None:
    output = subprocess.run(
        [
            stedgeai,
            "generate",
            "--target",
            "stm32wb",
            "--optimization",
            "time",
            "--input-data-type",
            "int8",
            "--name",
            CNN_NAME,
            "--model",
            str(model),
            "--workspace",
            str(scratch / "workspace"),
            "--output",
            str(app),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if output.returncode:
        details = "\n".join(output.stdout.splitlines()[-20:])
        raise RuntimeError(f"ST code generation failed:\n{details}")
    report = (app / f"{CNN_NAME}_generate_report.txt").read_text()
    operations = re.findall(r"^(?:smul|op)_\S+\s+([\d,]+)", report, re.MULTILINE)
    if not operations or re.search(
        r"^(?:smul|op)_\S*f32\S*\s+[1-9]", report, re.MULTILINE
    ):
        raise ValueError("The generated STM32 CNN contains floating-point operations")


def quantize(values: np.ndarray, scale: np.float32, zero: int) -> np.ndarray:
    return np.clip(np.rint(values / scale) + zero, -128, 127).astype(np.int8)


def adc_windows_and_table(
    normalized: np.ndarray,
    normalization: dict,
    scale: np.float32,
    zero: int,
) -> tuple[np.ndarray, np.ndarray]:
    means = np.asarray(normalization["mean"], dtype=np.float32)[:, None]
    scales = np.asarray(normalization["standard_deviation"], dtype=np.float32)[
        :, None
    ] + np.float32(normalization["epsilon"])
    counts = np.rint((normalized * scales + means) * ADC_MIDPOINT + ADC_MIDPOINT)
    if (counts < 0).any() or (counts >= ADC_LEVELS).any():
        raise ValueError("Replay windows contain values outside the 12-bit ADC range")
    windows = counts.astype(np.uint16)
    levels = np.arange(ADC_LEVELS, dtype=np.float32)
    lookup = quantize(
        ((levels - ADC_MIDPOINT) / ADC_MIDPOINT - means) / scales, scale, zero
    )
    channels = np.arange(8)[:, None]
    np.testing.assert_array_equal(
        lookup[channels, windows], quantize(normalized, scale, zero)
    )
    return windows, lookup


def write_header(path: Path, metadata: dict, table: np.ndarray) -> None:
    with path.open("w", encoding="ascii") as header:
        header.write(
            f"""// Generated from checkpoint SHA-256 {metadata["checkpoint_sha256"]}
#pragma once

#include <cstdint>

namespace EmgModel
{{
inline constexpr char kEncoderSignature[] = "{metadata["encoder_signature"]}";
inline constexpr char kClassifierSignature[] = "{metadata["classifier_signature"]}";
inline constexpr std::int8_t kAdcToInt8[8][{ADC_LEVELS}] = {{
"""
        )
        for row in table:
            header.write("    {\n")
            for start in range(0, len(row), 32):
                entries = ", ".join(str(value) for value in row[start : start + 32])
                header.write(f"        {entries},\n")
            header.write("    },\n")
        header.write("};\n} // namespace EmgModel\n")


def prepare(args: argparse.Namespace) -> None:
    source_exports = args.generated_dir.resolve()
    source_models = args.model_dir.resolve()
    gru_model = source_models / "gru_classifier_int8.onnx"
    gru_header = source_exports / "GRU" / "AI" / "App" / f"{GRU_NAME}.h"
    runtime = source_exports / "CNN" / "Middlewares" / "ST" / "AI"
    if not (runtime / "Lib" / "NetworkRuntime1210_CM33_GCC.a").is_file():
        raise ValueError(
            "Missing the Cortex-M33 GCC runtime in the original Cube AI exports"
        )
    output = args.output_directory.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    with TemporaryDirectory(prefix="emg-cube-full-int8-") as scratch_dir:
        scratch = Path(scratch_dir)
        onnx_model = scratch / "cnn_encoder_adc_int8.onnx"
        export_cnn(source_models / "cnn_encoder_int8.onnx", onnx_model)
        exports = scratch / "Generated_Cube_AI"
        app = exports / "CNN" / "AI" / "App"
        app.mkdir(parents=True)
        generate_cnn(args.stedgeai, onnx_model, app, scratch)
        cnn_header = app / f"{CNN_NAME}.h"
        cnn_scale, cnn_zero = quantization(cnn_header, "STAI_EMG_CNN_INT8_IN_1")
        embedding_quant = quantization(cnn_header, "STAI_EMG_CNN_INT8_OUT_1")
        if embedding_quant != quantization(gru_header, "STAI_EMG_GRU_INT8_IN_1"):
            raise ValueError("The CNN and GRU embedding quantization parameters differ")
        embedding_scale, embedding_zero = embedding_quant

        originals = scratch / "held_out"
        create_validation_data(args.checkpoint.resolve(), originals, 1)
        metadata = json.loads((originals / "metadata.json").read_text())
        labels = np.load(originals / "labels.npy", allow_pickle=False)
        normalized = np.load(originals / "sequence_inputs.npy", allow_pickle=False)
        windows, lookup = adc_windows_and_table(
            normalized, metadata["normalization"], cnn_scale, cnn_zero
        )
        expected_cnn = lookup[np.arange(8)[:, None], windows]
        cnn_inputs, cnn_outputs, cnn_signature = validate_stage(
            args.stedgeai,
            onnx_model,
            cnn_header,
            scratch / "cnn_host",
            "window",
            normalized.reshape(-1, 8, 400, 1),
            input_data_type="int8",
        )
        if cnn_inputs.dtype != np.int8 or cnn_outputs.dtype != np.int8:
            raise ValueError("The ST host CNN must use signed INT8 input and output")
        np.testing.assert_array_equal(
            cnn_inputs.reshape(expected_cnn.shape), expected_cnn
        )
        embeddings = cnn_outputs.reshape(len(labels), 5, 64)
        host_embeddings = (
            embeddings.astype(np.float32) - embedding_zero
        ) * embedding_scale
        gru_inputs, gru_outputs, gru_signature = validate_stage(
            args.stedgeai,
            gru_model,
            gru_header,
            scratch / "gru_host",
            "embeddings",
            host_embeddings,
        )
        if gru_inputs.dtype != np.int8 or gru_outputs.dtype != np.int8:
            raise ValueError("The ST host GRU must use signed INT8 input and output")
        np.testing.assert_array_equal(gru_inputs.reshape(embeddings.shape), embeddings)

        metadata.update(
            description="Raw 12-bit ADC windows and INT8 logits from ST host C models.",
            reference_backend="stedgeai-host-full-int8",
            encoder_signature=cnn_signature,
            classifier_signature=gru_signature,
            input_type="uint16",
            reference_dtype="int8",
        )
        metadata["label_accuracy_of_reference_model"] = float(
            np.mean(gru_outputs.reshape(len(labels), 6).argmax(1) == labels)
        )
        deployment = scratch / "deployment"
        deployment.mkdir()
        np.save(deployment / "sequence_inputs.npy", windows)
        np.save(
            deployment / "sequence_reference_outputs.npy",
            gru_outputs.reshape(len(labels), 6),
        )
        np.save(deployment / "labels.npy", labels)
        (deployment / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        write_header(deployment / "emg_model_config.h", metadata, lookup)

        middleware = exports / "CNN" / "Middlewares" / "ST"
        middleware.mkdir(parents=True)
        (middleware / "AI").symlink_to(runtime, target_is_directory=True)
        (exports / "GRU").symlink_to(source_exports / "GRU", target_is_directory=True)
        output.mkdir(parents=True)
        shutil.copytree(exports, output / exports.name, symlinks=True)
        shutil.copytree(deployment, output / deployment.name)
        shutil.copy2(onnx_model, output / onnx_model.name)
    print(
        f"Verified the ADC-to-INT8 and CNN-to-GRU bytes for {len(labels)} replay cases."
    )
    print(f"Wrote the integer-only deployment to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument(
        "--output-directory", type=Path, default=ARTIFACTS / "cube_ai_full_int8"
    )
    parser.add_argument("--stedgeai", default="stedgeai")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
