"""Run the project's local annotation and per-sequence scoring pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.anyscale.run_cpu_annotation_shard import annotate_and_score_panel, clean_conda_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-prefix", type=Path, required=True)
    parser.add_argument("--amr-db", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--decode-seed", type=int, required=True)
    parser.add_argument("--plannotate-workers", type=int, default=8)
    parser.add_argument("--amr-threads", type=int, default=4)
    args = parser.parse_args()
    metrics = annotate_and_score_panel(
        panel_df=pd.read_parquet(args.panel),
        gen_parquet=args.generations,
        fasta_path=args.fasta,
        ann_dir=args.output_dir,
        env_prefix=args.env_prefix,
        amr_db_dir=args.amr_db,
        conda_env=clean_conda_env(args.env_prefix),
        model_name=args.model_name,
        model_family=args.model_family,
        training_seed=args.training_seed,
        decode_seed=args.decode_seed,
        plannotate_workers=args.plannotate_workers,
        amr_threads=args.amr_threads,
    )
    print("per_sequence_metrics:", metrics)


if __name__ == "__main__":
    main()
