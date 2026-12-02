"""Offline audit of Reward v2 vs. v3 (extra-element + EOS + length penalties).

Uses real frozen_panel_v3 observations from eval/runs/rigor_20261116/results_v1/
all_observations.parquet to compare how v2 and v3 score clean vs. bloated/truncated
plasmids across cluster_base_s42 and exp2_v2.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compute_v3_audit(obs_path: Path) -> list[dict]:
    df = pd.read_parquet(obs_path)
    df = df[df["model_family"].isin(["cluster_base_s42", "exp2_v2"])].copy()

    # Reconstruct v2 proxy from observed f1_hard and evaluate v3 penalty impact.
    # (Exact v2 also includes ORF/tag terms; here we isolate the delta from
    # extra_component_penalty=0.03, extra_ori_amr_penalty=0.08, eos_penalty=0.15,
    # and length_penalty_per_kb=0.02 above 9 kb.)
    extra_pen = np.minimum(
        0.35,
        0.03 * df["extra_components"].astype(float)
        + 0.08 * df["extra_ori_amr"].astype(float),
    )
    eos_pen = np.where(df["has_eos"].astype(bool), 0.0, 0.15)
    len_pen = np.minimum(
        0.15,
        np.maximum(0.0, (df["length"].astype(float) - 9000.0) / 1000.0) * 0.02,
    )

    df["v2_f1"] = df["f1_hard"].astype(float)
    df["extra_penalty"] = extra_pen
    df["eos_penalty"] = eos_pen
    df["length_penalty"] = len_pen
    df["total_v3_penalty"] = extra_pen + eos_pen + len_pen
    df["v3_adjusted_score"] = np.maximum(0.0, df["v2_f1"] - df["total_v3_penalty"])

    # Clean faithful plasmids: useful_05=True, has_eos=True, extra_ori_amr=0
    df["is_clean_useful"] = (
        df["useful_05"].astype(bool)
        & df["has_eos"].astype(bool)
        & (df["extra_ori_amr"] == 0)
    )
    # Bloated/truncated plasmids: useful_05=True but truncated OR extra_ori_amr > 0
    df["is_bloated_useful"] = (
        df["useful_05"].astype(bool)
        & (~df["has_eos"].astype(bool) | (df["extra_ori_amr"] > 0))
    )

    rows: list[dict] = []
    for fam, g in df.groupby("model_family"):
        clean = g[g["is_clean_useful"]]
        bloated = g[g["is_bloated_useful"]]
        rows.append(
            {
                "model_family": str(fam),
                "n_obs": int(len(g)),
                "clean_useful_rate": float(g["is_clean_useful"].mean()),
                "bloated_useful_rate": float(g["is_bloated_useful"].mean()),
                "mean_extra_components": float(g["extra_components"].mean()),
                "mean_extra_ori_amr": float(g["extra_ori_amr"].mean()),
                "has_eos_rate": float(g["has_eos"].mean()),
                "mean_length_bp": float(g["length"].mean()),
                "v2_clean_score": float(clean["v2_f1"].mean()) if len(clean) else 0.0,
                "v2_bloated_score": float(bloated["v2_f1"].mean()) if len(bloated) else 0.0,
                "v2_clean_minus_bloated": (
                    float(clean["v2_f1"].mean() - bloated["v2_f1"].mean())
                    if len(clean) and len(bloated)
                    else 0.0
                ),
                "v3_clean_score": float(clean["v3_adjusted_score"].mean()) if len(clean) else 0.0,
                "v3_bloated_score": (
                    float(bloated["v3_adjusted_score"].mean()) if len(bloated) else 0.0
                ),
                "v3_clean_minus_bloated": (
                    float(clean["v3_adjusted_score"].mean() - bloated["v3_adjusted_score"].mean())
                    if len(clean) and len(bloated)
                    else 0.0
                ),
                "mean_extra_penalty": float(g["extra_penalty"].mean()),
                "mean_eos_penalty": float(g["eos_penalty"].mean()),
                "mean_length_penalty": float(g["length_penalty"].mean()),
            }
        )
    return rows


async def main() -> None:
    obs_path = Path("eval/runs/rigor_20261116/results_v1/all_observations.parquet")
    rows = compute_v3_audit(obs_path)
    print(json.dumps(rows, indent=2))
    try:
        import qualia

        tbl = qualia.table(
            "reward-v3-offline-audit",
            title="Offline Reward v2 vs v3 discrimination on rigor_20261116",
            replace_own=True,
        )
        receipt = await tbl.write(rows, row_ids=[r["model_family"] for r in rows])
        await tbl.flush()
        print("QUALIA_TABLE_RECEIPT:", json.dumps(receipt))
    except Exception as exc:
        print("Qualia table write skipped:", exc)


if __name__ == "__main__":
    asyncio.run(main())
