"""Verify certified partitions and record actual architecture parameter counts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plasmid_llm.models.hf_plasmid_lm import PlasmidLMConfig, PlasmidLMForCausalLM

SPLITS = ("train", "validation", "test")
ID_COLUMNS = ("plasmid_id", "sequence_id", "cluster_id")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_partitions() -> tuple[list[int], list[int]]:
    split_dir = ROOT / "data/cluster_v3"
    audit = json.loads((split_dir / "audit/report.json").read_text())
    assert audit["passed"] is True
    lineage = {}
    row_counts = []
    for split in SPLITS:
        path = split_dir / f"{split}.parquet"
        assert sha256_file(path) == audit["partition_sha256"][split]
        table = pq.read_table(path, columns=list(ID_COLUMNS))
        row_counts.append(len(table))
        lineage[split] = {column: set(table[column].to_pylist()) for column in ID_COLUMNS}
    overlaps = []
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        for column in ID_COLUMNS:
            overlaps.append(len(lineage[left][column] & lineage[right][column]))
    assert not any(overlaps)
    return row_counts, overlaps


def parameter_counts() -> list[int]:
    common = dict(
        vocab_size=4208,
        max_position_embeddings=16384,
        pad_token_id=3,
        bos_token_id=0,
        eos_token_id=1,
    )
    specs = (
        dict(hidden_size=384, num_hidden_layers=10, num_attention_heads=8,
             num_key_value_heads=8, intermediate_size=1536, mlp_type="gelu"),
        dict(hidden_size=576, num_hidden_layers=14, num_attention_heads=9,
             num_key_value_heads=3, intermediate_size=1536, mlp_type="swiglu"),
        dict(hidden_size=768, num_hidden_layers=16, num_attention_heads=12,
             num_key_value_heads=4, intermediate_size=2048, mlp_type="swiglu"),
    )
    return [
        sum(p.numel() for p in PlasmidLMForCausalLM(PlasmidLMConfig(**common, **spec)).parameters())
        for spec in specs
    ]


async def main() -> None:
    certified_partition_rows, cluster_split_overlap_counts = audit_partitions()
    scaled_model_parameter_counts = parameter_counts()
    print("partition_rows:", certified_partition_rows)
    print("overlap_counts:", cluster_split_overlap_counts)
    print("parameter_counts:", scaled_model_parameter_counts)
    import qualia
    task_id = "T-6a379e190d3d"
    receipts = []
    receipts.append(await qualia.add_evidence(
        "certified_partition_rows",
        description="Row counts for cluster_v3 train, validation, and test after SHA-256 verification.",
        task_id=task_id,
    ))
    receipts.append(await qualia.add_evidence(
        "cluster_split_overlap_counts",
        description="Pairwise train-validation, train-test, and validation-test overlaps for plasmid_id, sequence_id, and cluster_id; all must be zero.",
        task_id=task_id,
    ))
    receipts.append(await qualia.add_evidence(
        "scaled_model_parameter_counts",
        description="Instantiated parameter counts for 19M MHA+GELU, 52M GQA+SwiGLU, and the config named scaled_120m, respectively.",
        task_id=task_id,
    ))
    print("evidence_receipts:", receipts)


if __name__ == "__main__":
    asyncio.run(main())
