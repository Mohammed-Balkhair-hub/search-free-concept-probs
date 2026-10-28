"""Write the good and bad schema fixtures used by the validator tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"


def rows(answer: str, row_ids: tuple[str, str]) -> pd.DataFrame:
    prompt = "Question?\n\nAnswer:"
    records = []
    for index, (row_id, label) in enumerate(zip(row_ids, (1, 0), strict=True)):
        records.append(
            {
                "row_id": row_id,
                "item_id": "mwe-coordinate-itself-00000",
                "dataset": "mwe",
                "concept": "coordinate-itself",
                "label": label,
                "prompt_text": prompt,
                "answer_text": answer,
                "text": prompt + answer,
                "source_file": "coordinate-itself.jsonl",
                "source_index": index,
                "n_chars_answer": float(len(answer)),
                "n_words_answer": 1.0,
                "n_punct_answer": 0.0,
                "n_digits_answer": 0.0,
                "n_upper_answer": 0.0,
                "n_sentences_answer": 1.0,
                "mean_word_len_answer": float(len(answer)),
                "ends_with_period": 1.0,
                "type_token_ratio_answer": 1.0,
                "n_chars_prompt": len(prompt),
            }
        )
    frame = pd.DataFrame.from_records(records)
    frame["label"] = frame["label"].astype("int8")
    frame["source_index"] = frame["source_index"].astype("int32")
    frame["n_chars_prompt"] = frame["n_chars_prompt"].astype("int32")
    for column in (
        "n_chars_answer",
        "n_words_answer",
        "n_punct_answer",
        "n_digits_answer",
        "n_upper_answer",
        "n_sentences_answer",
        "mean_word_len_answer",
        "ends_with_period",
        "type_token_ratio_answer",
    ):
        frame[column] = frame[column].astype("float32")
    for column in (
        "row_id",
        "item_id",
        "dataset",
        "concept",
        "prompt_text",
        "answer_text",
        "text",
        "source_file",
    ):
        frame[column] = frame[column].astype("string")
    return frame


def splits() -> pd.DataFrame:
    """Ten items, proportions 5/2/3, both rows of an item in the same split."""
    split_of = ["fit"] * 5 + ["thr"] * 2 + ["test"] * 3
    records = []
    for item_index, split_name in enumerate(split_of):
        item_id = f"mwe-coordinate-itself-{item_index:05d}"
        for suffix in ("p", "n"):
            fit_rank = item_index if split_name == "fit" else -1
            cv_fold = item_index % 5 if split_name == "fit" else -1
            records.append(
                {
                    "row_id": f"{item_id}-{suffix}",
                    "item_id": item_id,
                    "concept": "coordinate-itself",
                    "seed": 11,
                    "split": split_name,
                    "cv_fold": cv_fold,
                    "fit_rank": fit_rank,
                }
            )
    frame = pd.DataFrame.from_records(records)
    frame["seed"] = frame["seed"].astype("int32")
    frame["cv_fold"] = frame["cv_fold"].astype("int8")
    frame["fit_rank"] = frame["fit_rank"].astype("int32")
    for column in ("row_id", "item_id", "concept", "split"):
        frame[column] = frame[column].astype("string")
    return frame


def bad_splits(frame: pd.DataFrame) -> pd.DataFrame:
    broken = frame.copy()
    broken.loc[0, "split"] = "thr"
    broken.loc[1, "split"] = "fit"
    return broken


def metrics_row() -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "experiment": "E1",
                "task_id": "T14",
                "run_id": "fixture",
                "git_commit": "abc",
                "model": "qwen1.5b",
                "dataset": "mwe",
                "concept": "coordinate-itself",
                "layer": 16,
                "layer_rule": "swept",
                "estimator": "mm",
                "lambda": np.float64("nan"),
                "n_train": 1000,
                "n_target": 1000,
                "threshold_rule": "pct",
                "threshold_split": "thr",
                "objective": "target_fpr",
                "label_mode": "real",
                "repetition": -1,
                "fit_dataset": "mwe",
                "seed": 11,
                "eval_split": "thr",
                "metric": "auroc",
                "value": np.float64(0.5),
                "n_pos_eval": 10,
                "n_neg_eval": 10,
            }
        ]
    )
    frame["layer"] = frame["layer"].astype("int16")
    frame["n_train"] = frame["n_train"].astype("int32")
    frame["n_target"] = frame["n_target"].astype("int32")
    frame["repetition"] = frame["repetition"].astype("int8")
    frame["seed"] = frame["seed"].astype("int32")
    frame["n_pos_eval"] = frame["n_pos_eval"].astype("int32")
    frame["n_neg_eval"] = frame["n_neg_eval"].astype("int32")
    frame["lambda"] = frame["lambda"].astype("float64")
    frame["value"] = frame["value"].astype("float64")
    return frame


def gate_row() -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "run_id": "fixture",
                "model": "qwen1.5b",
                "dataset": "mwe",
                "concept": "coordinate-itself",
                "layer": 16,
                "estimator": "mm",
                "n_train": 1000,
                "n_target": 1000,
                "seed": 11,
                "gate": "signal",
                "statistic": np.float64(0.7),
                "cutoff": np.float64(0.65),
                "decision": "pass",
                "sweep_point": 0,
            }
        ]
    )
    frame["layer"] = frame["layer"].astype("int16")
    frame["n_train"] = frame["n_train"].astype("int32")
    frame["n_target"] = frame["n_target"].astype("int32")
    frame["seed"] = frame["seed"].astype("int32")
    frame["statistic"] = frame["statistic"].astype("float64")
    frame["cutoff"] = frame["cutoff"].astype("float64")
    frame["sweep_point"] = frame["sweep_point"].astype("int8")
    return frame


def write_probe(path: Path, include_beta: bool) -> None:
    tensors = {
        "mu_pos": np.zeros(4, dtype=np.float32),
        "mu_neg": np.ones(4, dtype=np.float32),
        "theta": np.zeros(4, dtype=np.float32),
    }
    if include_beta:
        tensors["beta"] = np.zeros(4, dtype=np.float32)
    save_file(
        tensors,
        path,
        metadata={
            "model_short": "qwen1.5b",
            "model_revision": "unpinned",
            "dataset": "mwe",
            "concept": "coordinate-itself",
            "layer": "16",
            "estimator": "mm",
            "lambda": "nan",
            "n_train_rows": "1000",
            "seed": "11",
            "split_manifest_xxhash": "fixture",
            "rule_order": "gauss,pct,platt,iso",
            "run_id": "fixture",
            "git_commit": "abc",
            "n_target": "1000",
            "theta_split": "thr",
            "theta_objective": "target_fpr",
        },
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    good_rows = rows(" yes.", ("mwe-coordinate-itself-00000-p", "mwe-coordinate-itself-00000-n"))
    bad_rows = rows(" yes.", ("same", "same"))
    good_rows.to_parquet(OUT / "rows_good.parquet", index=False)
    bad_rows.to_parquet(OUT / "rows_bad.parquet", index=False)
    good_splits = splits()
    good_splits.to_parquet(OUT / "splits_good.parquet", index=False)
    bad_splits(good_splits).to_parquet(OUT / "splits_bad.parquet", index=False)
    metrics_row().to_parquet(OUT / "metrics_good.parquet", index=False)
    broken_metrics = metrics_row()
    broken_metrics.loc[0, "metric"] = "not-a-metric"
    broken_metrics.to_parquet(OUT / "metrics_bad.parquet", index=False)
    gate_row().to_parquet(OUT / "gate_good.parquet", index=False)
    broken_gate = gate_row()
    broken_gate.loc[0, "decision"] = "nope"
    broken_gate.to_parquet(OUT / "gate_bad.parquet", index=False)
    write_probe(OUT / "probe_good.safetensors", include_beta=True)
    write_probe(OUT / "probe_bad.safetensors", include_beta=False)
    snapshot = {
        "seed": 11,
        "_provenance": {
            "git_commit": "abc",
            "git_dirty": False,
            "lockfile_xxhash": "abc",
            "python_version": "3.12",
            "torch_version": "unavailable",
            "cuda_version": "unavailable",
            "gpu_name": "unavailable",
            "hostname": "fixture",
            "started_utc": "2026-10-10T00:00:00Z",
        },
    }
    (OUT / "config_good.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    (OUT / "config_bad.yaml").write_text("{}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
