"""Prepare normalization and held-out replay data for the Cube AI INT8 decoder."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .create_stm32_validation_data import create_validation_data, file_sha256

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts" / "cnn"
DEFAULT_MODEL_DIR = ARTIFACTS / "cube_ai_int8"
DEFAULT_CHECKPOINT = (
    ARTIFACTS / "CNNv1_50users_200mswindow_raw_no-notch_sequence5-gru64.pt"
)


def quantization(header: Path, tensor: str) -> tuple[np.float32, int]:
    source = header.read_text()
    scale = re.search(
        rf"^#define {tensor}_SCALE\s+\(([0-9.eE+-]+)f\)", source, re.MULTILINE
    )
    zero_point = re.search(
        rf"^#define {tensor}_ZERO_POINT\s+\((-?\d+)\)", source, re.MULTILINE
    )
    if scale is None or zero_point is None:
        raise ValueError(
            f"Missing INT8 quantization parameters for {tensor} in {header}"
        )
    return np.float32(scale[1]), int(zero_point[1])


def validate_stage(
    stedgeai: str,
    model: Path,
    header: Path,
    scratch: Path,
    name: str,
    inputs: np.ndarray,
    input_data_type: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run the generated ST C model on the host and read its actual I/O tensors."""
    scratch.mkdir()
    input_file = scratch / "inputs.npz"
    np.savez(input_file, **{name: inputs})
    output = scratch / "output"
    log = scratch / "validate.log"
    input_options = ["--input-data-type", input_data_type] if input_data_type else []
    with log.open("w") as stream:
        result = subprocess.run(
            [
                stedgeai,
                "validate",
                "--target",
                "stm32wb",
                "--mode",
                "host",
                "--optimization",
                "time",
                "--model",
                str(model.resolve()),
                "--valinput",
                str(input_file),
                "--workspace",
                str(scratch / "workspace"),
                "--output",
                str(output),
                *input_options,
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        details = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
        raise RuntimeError(f"ST validation failed for {model.name}:\n{details}")
    report = json.loads((output / "network_c_info_valid.json").read_text())
    signature = report["environment"]["tools"][0]["input_model"]["model_files"][0][
        "signature"
    ]
    generated = re.search(
        r'_ORIGIN_MODEL_SIGNATURE\s+"(0x[0-9a-f]+)"', header.read_text()
    )
    if generated is None or generated[1] != signature:
        raise ValueError(
            f"{header.name} was generated from a different model than {model.name}"
        )
    prefix = "network_val_c"
    return (
        np.load(output / f"{prefix}_inputs_1.npy", allow_pickle=False),
        np.load(output / f"{prefix}_outputs_1.npy", allow_pickle=False),
        signature,
    )


def deployment_header(metadata: dict) -> str:
    normalization = metadata["normalization"]
    means = normalization["mean"]
    scales = [
        value + normalization["epsilon"]
        for value in normalization["standard_deviation"]
    ]
    mean_literals = ", ".join(float(value).hex() + "f" for value in means)
    scale_literals = ", ".join(float(value).hex() + "f" for value in scales)
    return f"""// Generated from checkpoint SHA-256 {metadata["checkpoint_sha256"]}
#pragma once

namespace EmgModel
{{
inline constexpr float kChannelMean[] = {{{mean_literals}}};
inline constexpr float kChannelScale[] = {{{scale_literals}}};
inline constexpr char kEncoderSignature[] = "{metadata["encoder_signature"]}";
inline constexpr char kClassifierSignature[] = "{metadata["classifier_signature"]}";
}} // namespace EmgModel
"""


def prepare_deployment(
    checkpoint: Path,
    model_dir: Path,
    generated_dir: Path,
    output: Path,
    stedgeai: str,
    samples_per_class: int,
) -> None:
    encoder = model_dir / "cnn_encoder_int8.onnx"
    classifier = model_dir / "gru_classifier_int8.onnx"
    cnn_header = generated_dir / "CNN/AI/App/emg_cnn_int8.h"
    gru_header = generated_dir / "GRU/AI/App/emg_gru_int8.h"
    embedding_quant = quantization(cnn_header, "STAI_EMG_CNN_INT8_OUT_1")
    if embedding_quant != quantization(gru_header, "STAI_EMG_GRU_INT8_IN_1"):
        raise ValueError(
            "The CNN output and GRU input must use the same INT8 quantization"
        )
    embedding_scale, embedding_zero_point = embedding_quant
    logit_scale, logit_zero_point = quantization(gru_header, "STAI_EMG_GRU_INT8_OUT_1")
    model_hashes = {model.name: file_sha256(model) for model in (encoder, classifier)}

    with TemporaryDirectory(prefix="emg-cube-replay-") as working_dir:
        scratch = Path(working_dir)
        originals = scratch / "held_out"
        create_validation_data(checkpoint.resolve(), originals, samples_per_class)
        windows = np.load(originals / "sequence_inputs.npy", allow_pickle=False)
        labels = np.load(originals / "labels.npy", allow_pickle=False)
        flat_windows = windows.reshape(-1, 8, 400)

        cnn_inputs, cnn_outputs, encoder_signature = validate_stage(
            stedgeai, encoder, cnn_header, scratch / "cnn", "window", flat_windows
        )
        if not np.array_equal(cnn_inputs.reshape(flat_windows.shape), flat_windows):
            raise ValueError("ST host CNN inputs differ from the firmware windows")
        if cnn_outputs.dtype != np.int8:
            raise ValueError("ST host CNN did not emit signed INT8 embeddings")
        embeddings = cnn_outputs.reshape(len(labels), 5, 64)
        # ST validates against the float ONNX interface. Undo the quantization
        # for that interface, then verify that its C model receives the raw bytes.
        float_embeddings = (
            embeddings.astype(np.float32) - embedding_zero_point
        ) * embedding_scale
        gru_inputs, gru_outputs, classifier_signature = validate_stage(
            stedgeai,
            classifier,
            gru_header,
            scratch / "gru",
            "embeddings",
            float_embeddings,
        )
        if gru_inputs.dtype != np.int8 or not np.array_equal(
            gru_inputs.reshape(embeddings.shape), embeddings
        ):
            raise ValueError("ST host GRU inputs differ from the CNN output bytes")
        if gru_outputs.dtype != np.int8:
            raise ValueError("ST host classifier did not emit signed INT8 logits")
        logits = (
            gru_outputs.reshape(len(labels), 6).astype(np.float32) - logit_zero_point
        ) * logit_scale
        metadata = json.loads((originals / "metadata.json").read_text())

    metadata.update(
        description="Held-out windows and INT8 CNN–GRU reference logits from ST host C models.",
        onnx_sha256=model_hashes,
        encoder_signature=encoder_signature,
        classifier_signature=classifier_signature,
        reference_backend="stedgeai-host",
        label_accuracy_of_reference_model=float(np.mean(logits.argmax(1) == labels)),
    )
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "sequence_inputs.npy", windows)
    np.save(output / "sequence_reference_outputs.npy", logits)
    np.save(output / "labels.npy", labels)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "emg_model_config.h").write_text(deployment_header(metadata))
    print(
        f"Verified the INT8 handoff and wrote {len(labels)} ST replay sequences to {output}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument(
        "--output-directory", type=Path, default=DEFAULT_MODEL_DIR / "deployment"
    )
    parser.add_argument("--stedgeai", default="stedgeai")
    parser.add_argument("--samples-per-class", type=int, default=1)
    args = parser.parse_args()
    if args.samples_per_class <= 0:
        parser.error("--samples-per-class must be positive")
    prepare_deployment(
        args.checkpoint,
        args.model_dir,
        args.generated_dir,
        args.output_directory,
        args.stedgeai,
        args.samples_per_class,
    )


if __name__ == "__main__":
    main()
