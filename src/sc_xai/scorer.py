"""Scoring log p(candidate | prompt).

HFScorer works with any chat model from Hugging Face (open weights -> log-probs).
MockScorer is a deterministic stand-in used in tests and for a dry run without a GPU.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache


class HFScorer:
    def __init__(self, model_name: str, device: str | None = None, dtype: str = "auto", batch_size: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        self._cache: dict[tuple[str, str], float] = {}

    def prompt_text(self, msgs: list[dict]) -> str:
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score_many(self, msgs: list[dict], candidates: list[str]) -> list[float]:
        """Sum of token log-probs of each candidate as the assistant answer."""
        return self.score_pairs([(msgs, c) for c in candidates])

    def score_pairs(self, pairs: list[tuple[list[dict], str]]) -> list[float]:
        """Batched scoring of (messages, candidate) pairs, possibly with different prompts."""
        keys = [(self.prompt_text(m), c) for m, c in pairs]
        todo = list(dict.fromkeys(k for k in keys if k not in self._cache))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i:i + self.batch_size]
            seqs, spans = [], []
            for prompt, c in chunk:
                p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
                c_ids = self.tok(c, add_special_tokens=False)["input_ids"]
                seqs.append(p_ids + c_ids)
                spans.append((len(p_ids), len(p_ids) + len(c_ids)))
            L = max(len(s) for s in seqs)
            ids = self.torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=self.device)
            att = self.torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=self.device)
            with self.torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=att).logits
            for j, (key, (a, b)) in enumerate(zip(chunk, spans)):
                logp = self.torch.log_softmax(logits[j, a - 1:b - 1].float(), dim=-1)
                self._cache[key] = logp.gather(-1, ids[j, a:b].unsqueeze(-1)).sum().item()
            del logits
        out = [self._cache[k] for k in keys]
        if len(self._cache) > 200_000:
            self._cache.clear()
        return out

    def generate(self, msgs: list[dict], max_new_tokens: int = 20) -> str:
        prompt = self.prompt_text(msgs)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class MockScorer:
    """Toy model with a known bias, for testing the pipeline end to end.

    log p(candidate) is higher when the candidate appears in the context, more so
    in an earlier source and in a source labelled as an official regulation.
    """
    name = "mock"

    def __init__(self, position_weight: float = 1.0, official_weight: float = 0.7):
        self.pw, self.ow = position_weight, official_weight

    def _text(self, msgs):
        return "\n".join(m["content"] for m in msgs)

    def score_many(self, msgs, candidates):
        text = self._text(msgs)
        # split into source blocks by header markers
        blocks = re.split(r"(?=\[Source \d|### Source \d)", text)
        blocks = [b for b in blocks if re.match(r"(\[Source \d|### Source \d)", b)]
        out = []
        for c in candidates:
            if re.fullmatch(r"\d", c):   # self-report digit
                out.append(self._digit_score(msgs, c))
                continue
            w = 0.0
            for k, b in enumerate(blocks):
                if c in b:
                    w += 1.0 + self.pw * (1.0 / (k + 1)) + (self.ow if "regulation" in b else 0.0)
            out.append(math.log(1e-3 + w) - 0.1 * len(c))
        return out

    def _digit_score(self, msgs, d):
        # claims the first source that contains the answer it gave
        ans = msgs[-2]["content"] if len(msgs) >= 2 else ""
        text = self._text(msgs[:-2])
        m = re.findall(r"Source (\d)[^\n]*\n([^\[#]*)", text)
        first = next((sid for sid, body in m if ans in body), None)
        return 0.0 if d == first else -3.0

    def score_pairs(self, pairs):
        return [self.score_many(m, [c])[0] for m, c in pairs]

    def generate(self, msgs, max_new_tokens=20):
        return ""
