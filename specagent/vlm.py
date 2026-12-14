"""Open-source VLM run with Hugging Face transformers.

Two calls:
  choose()   - one forward pass; reads the probabilities of the answer letters
               from the next-token distribution. Gives the predicted class and a
               confidence that comes from the model's logits, not from text.
  generate() - free text / JSON generation (used for explanations).
Weights are downloaded into the machine the code runs on (Kaggle), never here."""
import torch

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class VLM:
    def __init__(self, name="Qwen/Qwen3.5-4B", device="cuda:0", dtype=torch.float16):
        import transformers
        self.name, self.device = name, device
        self.proc = transformers.AutoProcessor.from_pretrained(name)
        split = device == "auto"  # one copy spread over all GPUs, for models too big for one
        kw = {"device_map": "auto", "max_memory": {i: "13GiB" for i in range(torch.cuda.device_count())}} if split else {}
        self.device = "cuda:0" if split else device
        last = None
        for cname in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
            cls = getattr(transformers, cname, None)
            if cls is None:
                continue
            try:
                self.model = cls.from_pretrained(name, dtype=dtype, **kw)
                break
            except Exception as e:  # try the next auto class
                last = e
        else:
            raise last
        if not split:
            self.model = self.model.to(device)
        self.model.eval()
        tok = self.proc.tokenizer
        self.letter_ids = []
        for ch in LETTERS:
            ids = tok.encode(ch, add_special_tokens=False)
            assert len(ids) == 1, f"letter {ch} is not a single token"
            self.letter_ids.append(ids[0])

    def _inputs(self, system, parts):
        """parts: list of PIL images and strings, in order, for the user turn."""
        content = [{"type": "text", "text": p} if isinstance(p, str) else {"type": "image", "image": p} for p in parts]
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content}]
        return self.proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt", enable_thinking=False).to(self.device)

    def prompt_text(self, system, parts):
        return self.proc.tokenizer.decode(self._inputs(system, parts)["input_ids"][0])

    @torch.no_grad()
    def choose(self, system, parts, n_options):
        """Probabilities over the first n_options letters, and how much of the
        full next-token probability those letters hold (should be close to 1)."""
        logits = self.model(**self._inputs(system, parts)).logits[0, -1].float()
        full = torch.softmax(logits, -1)
        ids = self.letter_ids[:n_options]
        return torch.softmax(logits[ids], -1).cpu().numpy(), float(full[ids].sum())

    @torch.no_grad()
    def generate(self, system, parts, max_new_tokens=256):
        x = self._inputs(system, parts)
        out = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.tokenizer.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
