"""Aggregate per-sequence metrics into the shared PlasmidLM v3 campaign table."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path

import pandas as pd
import torch

DECODE_SEEDS = [42, 43, 44, 45]


def best_of_four(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame[frame.seed.isin(DECODE_SEEDS)].copy()
    selected = selected.sort_values(
        ["training_seed", "sample_id", "n_found", "viable", "faithfulness", "seed"],
        ascending=[True, True, False, False, False, True],
    )
    return selected.drop_duplicates(["training_seed", "sample_id"], keep="first")


def aggregate(args: argparse.Namespace) -> dict:
    frame = pd.concat([pd.read_parquet(path) for path in args.metrics], ignore_index=True)
    frame = frame[frame.panel_main].copy()
    if frame.empty:
        raise ValueError("No main-panel observations")
    clean = frame.useful_05.astype(bool) & frame.has_eos.astype(bool) & (frame.extra_ori_amr == 0)
    nan = math.nan
    best = best_of_four(frame) if frame.seed.nunique() == 4 else frame.iloc[0:0]
    best_clean = (
        best.useful_05.astype(bool) & best.has_eos.astype(bool) & (best.extra_ori_amr == 0)
        if len(best) else pd.Series(dtype=bool)
    )
    return {
        "run_id": args.run_id,
        "stage": args.stage,
        "architecture": args.architecture,
        "reward_version": args.reward_version,
        "params_m": float(args.params_m),
        "training_seed": int(args.training_seed),
        "checkpoint_step": float(args.checkpoint_step),
        "split": "cluster_v3",
        "eval_panel": args.eval_panel,
        "eval_population": args.eval_population,
        "n_obs": int(len(frame)),
        "n_clusters": int(frame.cluster_id.nunique()),
        "n_decode_seeds": int(frame.seed.nunique()),
        "decode_temperature": float(args.decode_temperature),
        "val_loss": float(args.val_loss) if args.val_loss is not None else nan,
        "val_token_acc": nan,
        "useful_05": float(frame.useful_05.mean()),
        "clean_useful_05": float(clean.mean()),
        "viable": float(frame.viable.mean()),
        "faithfulness": float(frame.faithfulness.mean()),
        "f1_hard": float(frame.f1_hard.mean()),
        "extra_components": float(frame.extra_components.mean()),
        "extra_ori_amr": float(frame.extra_ori_amr.mean()),
        "has_eos": float(frame.has_eos.mean()),
        "mean_length_bp": float(frame.length.mean()),
        "amr_intact_all_recall": float(frame.amr_orthogonal_intact_recall.mean()),
        "covered_amr_intact_recall": float(frame.amr_orthogonal_intact_covered_recall.mean())
        if "amr_orthogonal_intact_covered_recall" in frame else nan,
        "tag_peptide_recall": float(frame.tag_recall_prodigal_peptide.mean()),
        "best_of_4_useful": float(best.useful_05.mean()) if len(best) else nan,
        "best_of_4_clean_useful": float(best_clean.mean()) if len(best) else nan,
        "elapsed_s": nan,
        "sec_per_step": nan,
        "peak_mem_gb": nan,
        "generation_tokens_per_s": nan,
        "gpu": args.gpu or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "checkpoint_path": args.checkpoint_path,
        "source_artifact": ";".join(str(path) for path in args.metrics),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, action="append", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--reward-version", required=True)
    parser.add_argument("--params-m", type=float, required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--checkpoint-step", type=float, required=True)
    parser.add_argument("--eval-panel", required=True)
    parser.add_argument("--eval-population", choices=("validation", "test"), required=True)
    parser.add_argument("--decode-temperature", type=float, default=0.3)
    parser.add_argument("--val-loss", type=float)
    parser.add_argument("--gpu")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    row = aggregate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(row, indent=2, allow_nan=True) + "\n")
    print(json.dumps(row, indent=2, allow_nan=True))
    import qualia
    table = qualia.table("plasmidlm-v3-campaign")
    row_id = (
        f"{args.run_id}:{args.eval_panel}:train-seed-{args.training_seed}:"
        f"step-{args.checkpoint_step}"
    )
    receipt = await table.write([row], row_ids=[row_id])
    await table.flush()
    print("campaign_receipt:", json.dumps(receipt))


if __name__ == "__main__":
    asyncio.run(main())
