"""Recover comparable released baselines from archived frozen-panel observations."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OBSERVATIONS = ROOT / "eval/runs/rigor_20261116/results_v1/all_observations.parquet"
DECODE_SEEDS = [42, 43, 44, 45]


def best_of_four(group: pd.DataFrame) -> pd.DataFrame:
    selected = group[group.seed.isin(DECODE_SEEDS)].copy()
    selected = selected.sort_values(
        ["training_seed", "sample_id", "n_found", "viable", "faithfulness", "seed"],
        ascending=[True, True, False, False, False, True],
    )
    return selected.drop_duplicates(["training_seed", "sample_id"], keep="first")


def campaign_rows(observations: pd.DataFrame) -> list[dict]:
    rows = []
    source = observations[
        observations.panel_main
        & observations.model_family.isin(["cluster_base_s42", "exp2_v2"])
    ]
    nan = float("nan")
    for (family, training_seed), group in source.groupby(["model_family", "training_seed"]):
        training_seed = int(training_seed)
        run_id = family if family == "cluster_base_s42" else f"{family}_s{training_seed}"
        clean = group.useful_05.astype(bool) & group.has_eos.astype(bool) & (group.extra_ori_amr == 0)
        best = best_of_four(group)
        best_clean = best.useful_05.astype(bool) & best.has_eos.astype(bool) & (best.extra_ori_amr == 0)
        checkpoint = (
            "McClain/PlasmidLM-kmer6@v2.0"
            if family == "cluster_base_s42"
            else f"McClain/PlasmidLM-kmer6-GRPO-plannotate@v2-seed{training_seed}"
        )
        rows.append({
            "run_id": run_id,
            "stage": "released_baseline",
            "architecture": "dense_mha_gelu",
            "reward_version": "supervised" if family == "cluster_base_s42" else "grpo_v2",
            "params_m": 19.318656,
            "training_seed": training_seed,
            "checkpoint_step": nan,
            "split": "cluster_v3",
            "eval_panel": "frozen_panel_v3_main",
            "eval_population": "test",
            "n_obs": int(len(group)),
            "n_clusters": int(group.cluster_id.nunique()),
            "n_decode_seeds": int(group.seed.nunique()),
            "decode_temperature": 0.3,
            "val_loss": nan,
            "val_token_acc": nan,
            "useful_05": float(group.useful_05.mean()),
            "clean_useful_05": float(clean.mean()),
            "viable": float(group.viable.mean()),
            "faithfulness": float(group.faithfulness.mean()),
            "f1_hard": float(group.f1_hard.mean()),
            "extra_components": float(group.extra_components.mean()),
            "extra_ori_amr": float(group.extra_ori_amr.mean()),
            "has_eos": float(group.has_eos.mean()),
            "mean_length_bp": float(group.length.mean()),
            "amr_intact_all_recall": float(group.amr_orthogonal_intact_recall.mean()),
            "covered_amr_intact_recall": float(group.amr_orthogonal_intact_covered_recall.mean()),
            "tag_peptide_recall": float(group.tag_recall_prodigal_peptide.mean()),
            "best_of_4_useful": float(best.useful_05.mean()),
            "best_of_4_clean_useful": float(best_clean.mean()),
            "elapsed_s": nan,
            "sec_per_step": nan,
            "peak_mem_gb": nan,
            "generation_tokens_per_s": nan,
            "gpu": "archived",
            "checkpoint_path": checkpoint,
            "source_artifact": str(OBSERVATIONS.relative_to(ROOT)),
        })
    return sorted(rows, key=lambda row: (row["run_id"], row["training_seed"]))


async def main() -> None:
    observations = pd.read_parquet(OBSERVATIONS)
    rows = campaign_rows(observations)
    assert len(rows) == 4
    assert all(row["n_clusters"] == 468 for row in rows)
    assert all(row["n_decode_seeds"] == 4 for row in rows)
    print(json.dumps(rows, indent=2, allow_nan=True))
    import qualia
    table = qualia.table(
        "plasmidlm-v3-campaign",
        title="Scaling and post-training candidates on cluster-disjoint evaluations",
        replace_own=True,
    )
    row_ids = [f"released:{row['run_id']}" for row in rows]
    receipt = await table.write(rows, row_ids=row_ids)
    await table.flush()
    print("campaign_receipt:", json.dumps(receipt))


if __name__ == "__main__":
    asyncio.run(main())
