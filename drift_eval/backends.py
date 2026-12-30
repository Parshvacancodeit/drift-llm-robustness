"""Model backends. Each exposes:
  score_yes_no(messages)      -> (logp_yes, logp_no) for the first assistant token
  generate(messages, n)       -> greedy text continuation (chat formatted)
  token_logprobs(prefix, text)-> per-token log-probs of `text` given raw `prefix` (no chat template)
  complete(prefix, n)         -> greedy raw continuation of `prefix`
"""
import hashlib
import math

YES = ["Yes", "yes", " Yes", " yes"]
NO = ["No", "no", " No", " no"]


def _lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _as_ids(x):
    """apply_chat_template returns a plain list in older transformers and a dict-like object in newer ones."""
    return list(x["input_ids"] if hasattr(x, "keys") else x)


def _first_ids(tok, words):
    ids = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if t:
            ids.add(t[0])
    return sorted(ids)


class MLXBackend:
    def __init__(self, repo):
        import mlx.core as mx
        from mlx_lm import load
        self.mx = mx
        self.model, self.tok = load(repo)
        self.yes, self.no = _first_ids(self.tok, YES), _first_ids(self.tok, NO)

    def _logits(self, ids):
        x = self.model(self.mx.array([ids]))[0].astype(self.mx.float32)
        return x - self.mx.logsumexp(x, axis=-1, keepdims=True)   # log-probabilities

    def _chat(self, messages):
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)

    def score_yes_no(self, messages):
        x = self.model(self.mx.array([self._chat(messages)]))[0, -1].astype(self.mx.float32)   # last position only
        lp = x - self.mx.logsumexp(x, axis=-1, keepdims=True)
        return _lse([lp[i].item() for i in self.yes]), _lse([lp[i].item() for i in self.no])

    def generate(self, messages, n):
        from mlx_lm import generate
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return generate(self.model, self.tok, prompt=prompt, max_tokens=n, verbose=False).strip()

    def token_logprobs(self, prefix, text):
        p = self.tok.encode(prefix, add_special_tokens=False)
        full = self.tok.encode(prefix + text, add_special_tokens=False)
        lp = self._logits(full)
        return [lp[i - 1, full[i]].item() for i in range(len(p), len(full))]

    def complete(self, prefix, n):
        from mlx_lm import generate
        return generate(self.model, self.tok, prompt=prefix, max_tokens=n, verbose=False)


class HFBackend:
    def __init__(self, repo, adapter=None, quant=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(repo)
        if torch.cuda.is_available():  # CARC GPUs: shard large checkpoints across all visible GPUs
            # bfloat16 needs an Ampere-or-newer GPU (A40, A100, L40S); older V100/P100 cards use full float32 instead
            dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float32
            if quant == "8bit":  # 72B on limited hardware: LLM.int8 weights (~75 GB), compute in bf16; reported as a limitation
                from transformers import BitsAndBytesConfig
                self.model = AutoModelForCausalLM.from_pretrained(
                    repo, quantization_config=BitsAndBytesConfig(load_in_8bit=True), torch_dtype=dt, device_map="auto").eval()
            else:
                self.model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt, device_map="auto").eval()
        else:
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            # CPU: bfloat16 is fast on modern CPUs and has the same range as the GPU runs; float16 is slow on CPU
            dt = torch.float16 if dev == "mps" else torch.bfloat16
            self.model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt).to(dev).eval()
        if adapter:  # fine-tuned variant: base weights stay untouched; the small LoRA add-on is loaded on top
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        self.dev = self.model.device
        self.yes, self.no = _first_ids(self.tok, YES), _first_ids(self.tok, NO)

    def _logits(self, ids):
        with self.torch.no_grad():
            out = self.model(self.torch.tensor([ids], device=self.dev)).logits[0].float()
        return self.torch.log_softmax(out, -1).cpu()

    def score_yes_no(self, messages):
        ids = _as_ids(self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))
        with self.torch.no_grad():  # last position only: the Yes/No answer slot
            x = self.model(self.torch.tensor([ids], device=self.dev)).logits[0, -1].float()
        lp = self.torch.log_softmax(x, -1).cpu()
        return _lse([lp[i].item() for i in self.yes]), _lse([lp[i].item() for i in self.no])

    def _gen(self, ids, n):
        with self.torch.no_grad():
            out = self.model.generate(self.torch.tensor([ids], device=self.dev), max_new_tokens=n, do_sample=False)
        return self.tok.decode(out[0, len(ids):], skip_special_tokens=True)

    def generate(self, messages, n):
        return self._gen(_as_ids(self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)), n).strip()

    def token_logprobs(self, prefix, text):
        p = self.tok.encode(prefix, add_special_tokens=False)
        full = self.tok.encode(prefix + text, add_special_tokens=False)
        lp = self._logits(full)
        return [lp[i - 1, full[i]].item() for i in range(len(p), len(full))]

    def complete(self, prefix, n):
        return self._gen(self.tok.encode(prefix, add_special_tokens=False), n)


class MockBackend:
    """Deterministic stand-in for testing the pipeline end to end; not a language model."""

    def __init__(self, repo):
        self.skill = {"mock-small": 0.6, "mock-large": 1.6}.get(repo, 1.0)

    def _h(self, s):
        return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 2**32

    def score_yes_no(self, messages):
        text = messages[-1]["content"]
        gold_yes = getattr(self, "hint", "Yes") == "Yes"  # the runner sets the gold label for the mock only
        noise = self._h(text) - 0.5
        informal = sum(t in text for t in [" tbh", " rn", " ngl", " lol", " u ", " gonna"]) + (text.count(".") == 0)
        margin = self.skill * (1.0 - 0.35 * informal) + 1.5 * noise
        return (margin, -margin) if gold_yes else (-margin, margin)

    def generate(self, messages, n):
        return messages[-1]["content"].split('Message: "')[-1].rstrip('"').capitalize()

    def token_logprobs(self, prefix, text):
        return [-(1.0 + 3 * self._h(prefix + w)) for w in text.split()]

    def complete(self, prefix, n):
        return " ".join(prefix.split()[-3:])


def make(spec):
    kind, repo = spec["backend"], spec["repo"]
    if spec.get("adapter") or spec.get("quant"):
        assert kind == "hf", "adapters / quantization are supported on the hf backend only"
        return HFBackend(repo, spec.get("adapter"), spec.get("quant"))
    return {"mlx": MLXBackend, "hf": HFBackend, "mock": MockBackend}[kind](repo)
