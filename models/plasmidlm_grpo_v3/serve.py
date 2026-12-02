import contextlib

import torch

# Bundle the custom classes referenced by the serialized model and tokenizer.
from plasmid_llm.models.hf_plasmid_lm import PlasmidKmerTokenizer, PlasmidLMForCausalLM


class Model:
    def setup(self, artifacts):
        self.model = artifacts["model"]
        self.tokenizer = artifacts["tokenizer"]
        self.device = getattr(self, "device", "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = "<PAD>"
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = "<EOS>"
        self._pad_id = self.tokenizer.pad_token_id
        self._eos_id = self.tokenizer.eos_token_id

    def predict(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.85,
        top_k: int = 50,
        top_p: float = 0.95,
        seed: int = 42,
    ) -> str:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not 1 <= max_new_tokens <= 4096:
            raise ValueError("max_new_tokens must be between 1 and 4096")
        if temperature <= 0:
            raise ValueError("temperature must be positive; use top_k=1 for greedy decoding")
        if top_k < 0 or not 0 < top_p <= 1:
            raise ValueError("top_k must be nonnegative and top_p must be in (0, 1]")

        torch.manual_seed(seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = encoded["input_ids"].shape[1]
        model = getattr(self.model, "_orig_mod", self.model)
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.startswith("cuda")
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast:
            output = model.generate_simple(
                input_ids=encoded["input_ids"],
                attention_mask=encoded.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self._eos_id,
                pad_token_id=self._pad_id,
            )
        completion = output[0, prompt_len:]
        return prompt + self.tokenizer.decode(completion, skip_special_tokens=False)
