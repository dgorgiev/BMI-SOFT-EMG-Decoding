"""Compare clean CNN–GRU inference with one single-channel dropout per test trial."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from bmiemg.data.epn612.loader import load_user_trials
from bmiemg.models.evaluation import evaluate_classification
from bmiemg.preprocessing.emg import (
    ChannelNormalizationStats,
    milliseconds_to_samples,
    normalize_emg_channels,
)
from bmiemg.preprocessing.segmentation import labelled_interval
from scripts.cnn.export_executorch import load_board_checkpoint
from scripts.epn612.adaptation import (
    BoardAdaptationConfig,
    adapt_trial,
    board_counts_to_normalized,
)
from scripts.epn612.dataset import (
    DATASET_SPLIT_NAMES,
    WindowConfig,
    assign_trial_splits,
    build_causal_sequence_indices,
    window_start_indices,
)
from scripts.epn612.split import select_participant_splits

# Set this to the checkpoint to use when --checkpoint is omitted.
MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts/cnn/CNNv1_50users_200mswindow_raw_no-notch_sequence5-gru64.pt"
)
DROPOUT_MS = 100


def print_metrics(
    title: str,
    targets: np.ndarray,
    clean: np.ndarray,
    disrupted: np.ndarray,
) -> None:
    print(f"\n{title} ({len(targets):,} sequences)")
    if targets.size == 0:
        return

    clean_metrics = evaluate_classification(targets, clean)
    fields = (
        ("Accuracy", "accuracy"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Macro F1", "macro_f1"),
    )
    disrupted_metrics = evaluate_classification(targets, disrupted)
    print(f"{'Metric':<20} {'Clean':>9} {'Disrupted':>10} {'Change (pp)':>12}")
    for label, field in fields:
        before = getattr(clean_metrics, field)
        after = getattr(disrupted_metrics, field)
        print(
            f"{label:<20} {before:>9.3%} {after:>10.3%} {100 * (after - before):>+12.3f}"
        )


@torch.inference_mode()
def benchmark(
    checkpoint_path: Path,
    dataset_root: Path | None,
    seed: int,
    *,
    dropout_ms: int = DROPOUT_MS,
    all_channels: bool = False,
) -> None:
    checkpoint, model = load_board_checkpoint(checkpoint_path)
    experiment = checkpoint["experiment_config"]
    data = experiment["data"]
    participant_id = data["participant_id"]
    split_seed = experiment["random_seed"]

    class_labels = np.asarray(checkpoint["class_labels"])
    label_to_index = {label: index for index, label in enumerate(class_labels)}
    adaptation = BoardAdaptationConfig(**data["adaptation"])
    window = WindowConfig(**data["windows"])
    saved = checkpoint["input"]["normalization"]
    stats = ChannelNormalizationStats(
        mean=saved["mean"],
        standard_deviation=saved["standard_deviation"],
        epsilon=saved["epsilon"],
    )
    split = select_participant_splits(
        dataset_root or Path(data["root"]),
        participant_id=participant_id,
        max_participants=data["max_participants"],
        ratios=dict(zip(("train", "val", "test"), data["split_ratios"], strict=True)),
        random_seed=split_seed,
    )
    participants = [
        participant
        for participant in split.participants
        if participant_id is not None
        or split.assignments[participant.participant_id] == "test"
    ]
    rng = np.random.default_rng(seed)
    duration = milliseconds_to_samples(
        dropout_ms, checkpoint["input"]["sampling_rate_hz"]
    )

    print(f"Checkpoint: {checkpoint_path}", flush=True)
    channel_description = " across all channels" if all_channels else ""
    print(
        f"Dropout: {dropout_ms} ms ({duration} samples){channel_description} "
        f"per trial, seed {seed}",
        flush=True,
    )
    targets, clean, disrupted, overlap = [], [], [], []
    trial_count = 0
    for participant in participants:
        trials = (
            trial
            for trial in load_user_trials(
                participant.source_path, section="trainingSamples"
            )
            if trial.gesture in label_to_index
        )
        if participant_id is not None:
            # Reconstruct the same gesture-stratified trial split as training.
            eligible_trials = list(trials)
            assignments = assign_trial_splits(
                eligible_trials,
                ratios=dict(
                    zip(DATASET_SPLIT_NAMES, data["split_ratios"], strict=True)
                ),
                random_seed=split_seed,
            )
            trials = (
                trial
                for trial in eligible_trials
                if assignments[trial.trial_id] == "test"
            )

        for trial in trials:
            board = adapt_trial(trial, adaptation)
            signal = board_counts_to_normalized(
                board.emg_counts, board.adc_resolution_bits
            )
            latest_start = signal.shape[1] - duration
            if latest_start < 0:
                raise ValueError(
                    f"{participant.participant_id}:{trial.trial_id} is shorter than {dropout_ms} ms"
                )
            channels = slice(None) if all_channels else rng.integers(signal.shape[0])
            start = rng.integers(latest_start + 1)
            end = start + duration
            muted = signal.copy()
            muted[channels, start:end] = 0
            trial_count += 1

            # Mirror the training window grid for both versions of this trial.
            first, stop = labelled_interval(trial)
            scale = board.sampling_rate_hz / trial.sampling_rate_hz
            starts = window_start_indices(
                round(first * scale), min(signal.shape[1], round(stop * scale)), window
            )
            if starts.size == 0:
                continue

            size = window.size_samples
            context = np.asarray(
                build_causal_sequence_indices(len(starts), window.sequence_length)
            )
            for recording, predictions in ((signal, clean), (muted, disrupted)):
                frames = np.stack([recording[:, i : i + size] for i in starts])
                inputs = torch.from_numpy(
                    normalize_emg_channels(frames, stats)[context]
                )
                predictions.extend(model(inputs).argmax(dim=1).tolist())

            targets.extend([label_to_index[trial.gesture]] * len(starts))
            intersects = (starts < end) & (starts + size > start)
            overlap.extend(intersects[context].any(axis=1))

    if not targets:
        raise ValueError("The checkpoint's test split produced no sequences")

    truth, clean_labels, disrupted_labels = (
        class_labels[indices] for indices in (targets, clean, disrupted)
    )
    affected = np.asarray(overlap, dtype=bool)
    print(f"Test split: {len(participants)} participants, {trial_count:,} trials")
    print_metrics("All test sequences", truth, clean_labels, disrupted_labels)
    print_metrics(
        "Sequences overlapping a dropout",
        truth[affected],
        clean_labels[affected],
        disrupted_labels[affected],
    )

    clean_correct = clean_labels == truth
    disrupted_correct = disrupted_labels == truth
    print(
        f"\nChanged predictions: {np.count_nonzero(clean_labels != disrupted_labels):,}"
    )
    print(
        f"Correct to incorrect: {np.count_nonzero(clean_correct & ~disrupted_correct):,}"
    )
    print(
        f"Incorrect to correct: {np.count_nonzero(~clean_correct & disrupted_correct):,}"
    )


def main(*, all_channels: bool = False) -> None:
    description = (
        "Compare clean CNN–GRU inference with one simultaneous all-channel dropout per test trial."
        if all_channels
        else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODEL_PATH,
        help="Trusted WBA65-compatible CNN–GRU checkpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Override the EPN-612 dataset location saved in the checkpoint",
    )
    parser.add_argument(
        "--seed", type=int, default=2026, help="Dropout seed (default: 2026)"
    )
    parser.add_argument(
        "--dropout-ms",
        type=int,
        default=DROPOUT_MS,
        help="Dropout duration in milliseconds (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.dropout_ms <= 0:
        parser.error("--dropout-ms must be positive")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    benchmark(
        args.checkpoint,
        args.dataset_root,
        args.seed,
        dropout_ms=args.dropout_ms,
        all_channels=all_channels,
    )


if __name__ == "__main__":
    main()
