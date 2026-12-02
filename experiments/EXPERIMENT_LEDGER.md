# PlasmidLM Experiment Ledger

Tracking branch: `feat/scaling-fast-inference-reward-v3` (branched from `origin/main` `ea0a924`, `v2.0.1`).

## Released Baselines (`rigor_20261116`, `frozen_panel_v3`, n=468 clusters, 4 decode seeds)

| Run ID | Params / Arch | Val Loss (best / final) | `useful_05` | `viable` | `faithfulness` | `f1_hard` | `extra_comp` | `extra_ori_amr` | `has_eos` | Mean Len (bp) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cluster_base_s42` (`v2.0` base) | 19.3M dense MHA+GELU (L=10, d=384, H=8) | `0.8451` @57k / `0.9867` @100k | 47.7% | 74.1% | 43.7% | 48.0% | 2.28 | 0.574 | 77.6% | 8,333 |
| `exp2_v2` (3-seed GRPO-v2) | 19.3M (from `cluster_base_s42`) | — | 58.0% ± 0.7% | 83.3% | 49.2% | 50.2% | 3.23 | 0.773 | 29.2% | 11,138 |
| `reference_control` (Addgene ceiling) | Ground truth | — | 94.7% | 94.9% | 75.8% (100% clean) | — | — | — | — | — |

## Commit Log (`feat/scaling-fast-inference-reward-v3`)

1. **`27cc35f`** — Architecture scaling + fast inference engine:
   - Backward-compatible GQA (`num_key_value_heads`), SwiGLU (`mlp_type="swiglu"`), and `attention_dropout`/`hidden_dropout` in `PlasmidLMConfig`, `PlasmidLMForCausalLM`, `PretrainingConfig`, and `pretraining/train.py`.
   - Persistent static KV buffer + progressive KV-bucketed CUDA graph cache in `generate_simple()`, fast greedy/top-p sampling, and elimination of per-step `active_flags` / host-to-device position allocations.
   - Unit tests: `tests/test_fast_inference_and_arch.py` (8 passed, including exact greedy match on `cluster_base_s42`).
2. **`9b7dcaa`** — Reward v3 extra-element/EOS penalties + Dr.GRPO + GRPO throughput:
   - Added `extra_component_penalty`, `extra_ori_amr_penalty`, `extra_penalty_cap`, and `exclude_noisy_tokens` to `PlannotateV2Scorer` (all disabled by default for full backward compatibility).
   - Added `eos_penalty` and `has_eos_rate`/`truncated_rate` logging to `GRPOAlgorithm` and `PostTrainingConfig`.
   - Added Dr.GRPO `length_norm_mode="fixed_max"` to `grpo_loss`.
   - Eliminated redundant `get_kl()` full-sequence forward pass in `GRPOAlgorithm.step()` by reusing `old_lps`/`ref_lps`, and added micro-batched `ModelActor.get_log_probs()` for memory-safe scaling.
   - Unit tests: `tests/test_reward_v3_and_grpo.py` (full suite: `128 passed, 12 skipped`).
3. **Scaled configs, fixed-bucket non-CUDA decode refinement, audit/benchmark scripts, & ledger**:
   - Switched non-CUDA `decode_one_token` / `generate_simple` to progressive fixed KV buckets (`[512, 1024, 2048, 4096]`) + fast non-CUDA GQA dispatch after MPS profiling caught per-step shape thrashing.
   - Added `pretraining/configs/cluster_disjoint_scaled_60m.py` (`52.0M` GQA 9:3 + SwiGLU, `load_best_model_at_end=True`, `early_stopping_patience=12`), `pretraining/configs/cluster_disjoint_scaled_120m.py` (`122M` GQA 12:4 + SwiGLU), and `post_training/configs/grpo_v3_specificity.py`.
   - Added `scripts/audit_reward_v3_offline.py`, `scripts/benchmark_gpu_and_scaling_pilot.py`, and `scripts/run_scaling_pilot_local.py`.

## Empirical Results

### Exp A — Offline Reward v2 vs. v3 Discrimination Audit (`rigor_20261116`, `frozen_panel_v3`)
Script: `python scripts/audit_reward_v3_offline.py` (source: `eval/runs/rigor_20261116/results_v1/all_observations.parquet`).
Evaluates `extra_component_penalty=0.03`, `extra_ori_amr_penalty=0.08` (cap `0.35`), `eos_penalty=0.15`, `length_penalty_per_kb=0.02` (>9 kb).

| Model Family | n | Clean Useful (`useful_05 & has_eos & extra_ori_amr==0`) | Bloated/Truncated Useful | v2 Clean vs. Bloated Margin | v3 Clean vs. Bloated Margin | Mean Extra / EOS / Len Penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cluster_base_s42` | 1,876 | 24.4% | 23.3% | `+0.100` (`0.754` vs `0.654`) | `+0.328` (`0.706` vs `0.378`) | `0.108` / `0.034` / `0.021` |
| `exp2_v2` | 5,628 | **8.3%** | **49.8%** | `+0.059` (`0.728` vs `0.669`) | **`+0.314`** (`0.652` vs `0.338`, **5.3×**) | `0.143` / `0.106` / `0.051` |

### Exp B — Decode Throughput & KV-Cache Footprint Benchmark (Apple M4 MPS, `B=8`, `1,024` new tokens)
Measured in `float16` on Apple M4 MPS (`torch 2.9.1`).

| Model | Params | 4k KV Cache / Seq | `old_full_kv` (tok/s) | `new_bucketed_kv` (tok/s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `19m_mha_gelu` (baseline) | 19.32M | 62.91 MB | 275.2 | 212.0* | — |
| `52m_gqa_swiglu` (GQA 9:3) | 51.99M | **44.04 MB** (**3× smaller than MHA**) | 124.8 | **143.9** | **+15.3%** |
| `58m_mha_swiglu` (MHA 9:9) | 58.18M | 132.12 MB | 213.9 | **238.9** | **+11.7%** |

*\*Note: On MPS, strided slicing of small MHA KV tensors incurs a Metal contiguous-copy overhead; on CUDA, persistent cached bucketed CUDA graphs read strided KV views directly without copy and eliminate per-step graph re-capture.*

### Next GPU Runs Ready to Launch (NVIDIA L40S / A100)
1. **CUDA inference + 400-step scaling pilot**:
   ```bash
   PLASMID_SPLIT_DIR=data/cluster_v3 PILOT_STEPS=400 python scripts/benchmark_gpu_and_scaling_pilot.py
   ```
2. **Full 52M GQA+SwiGLU pretraining on certified `cluster_v3`**:
   ```bash
   PLASMID_SPLIT_DIR=data/cluster_v3 PLASMID_SPLIT_AUDIT=data/cluster_v3/audit/report.json \
   PLASMID_RUN_ID=v3_base python -m pretraining.train pretraining/configs/cluster_disjoint_scaled_60m.py
   ```
3. **GRPO-v3 specificity & EOS-controlled post-training**:
   ```bash
   PLASMID_RUN_ID=v3_grpo PLASMID_BASE_MODEL=checkpoints/v3_base_scaled60m_s42/final \
   PLASMID_TRAIN_PROMPTS=data/cluster_v3/train.parquet PLASMID_VALIDATION_PROMPTS=data/cluster_v3/validation.parquet \
   python -m post_training.runners.run post_training/configs/grpo_v3_specificity.py
   ```
