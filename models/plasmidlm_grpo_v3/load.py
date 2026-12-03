import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from models.plasmidlm_grpo_v3.serve import Model
from plasmid_llm.models.hf_plasmid_lm import PlasmidLMForCausalLM
from plasmid_llm.models.hf_plasmid_lm.tokenization_kmer import PlasmidKmerTokenizer

CHECKPOINT = Path(os.environ.get(
    "PLASMID_PUBLISH_CHECKPOINT",
    str(REPO / "checkpoints/grpo_v3_candidate_v3_s42/step_50"),
))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = PlasmidLMForCausalLM.from_pretrained(
    CHECKPOINT,
    dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
).to(DEVICE).eval()
tokenizer = PlasmidKmerTokenizer.from_pretrained(CHECKPOINT, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = "<PAD>"
if tokenizer.eos_token is None:
    tokenizer.eos_token = "<EOS>"

panel = pd.read_parquet(REPO / "eval/runs/scaling_v3/inputs/validation_panel_v1.parquet")
eval_prompts = panel["prompt"].iloc[:3].tolist()
serving = Model()
serving.device = DEVICE
serving.setup({"model": model, "tokenizer": tokenizer})
check_inputs = [
    {
        "prompt": prompt,
        "max_new_tokens": 64,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
        "seed": 42,
    }
    for prompt in eval_prompts
]
expected_greedy = [serving.predict(**inputs) for inputs in check_inputs]
# CUDA graphs are runtime-only and cannot be pickled; serving rebuilds them on demand.
model._decode_cache.clear()

validation_summary_path = REPO / "eval/runs/grpo_v3_candidate_step50_s42_campaign.json"
validation_summary = (
    json.loads(validation_summary_path.read_text()) if validation_summary_path.exists() else {}
)
frozen_summary_path = REPO / "eval/runs/grpo_v3_candidate_step50_frozen_s42_campaign.json"
frozen_summary = (
    json.loads(frozen_summary_path.read_text()) if frozen_summary_path.exists() else {}
)
