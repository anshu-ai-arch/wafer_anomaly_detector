"""Frozen image encoders used for baselines and (later) example retrieval."""
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor


def _tensor(x):
    return x if torch.is_tensor(x) else x.pooler_output


class Embedder:
    def __init__(self, name, device=None):
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.is_dino = "dino" in name.lower()
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()

    @torch.inference_mode()
    def images(self, pil_iter, n=None, batch=64):
        """L2-normalised embeddings for an iterable of PIL images."""
        out, buf = [], []

        def flush():
            px = self.proc(images=buf, return_tensors="pt")["pixel_values"].to(self.device)
            with torch.autocast(self.device, enabled=self.device == "cuda"):
                if self.is_dino:  # CLS token + mean of patch tokens
                    h = self.model(pixel_values=px).last_hidden_state
                    f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
                else:
                    f = _tensor(self.model.get_image_features(pixel_values=px))
            out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
            buf.clear()

        for im in pil_iter:
            buf.append(im)
            if len(buf) == batch:
                flush()
        if buf:
            flush()
        return np.concatenate(out)

    @torch.inference_mode()
    def texts(self, prompts):
        """L2-normalised text embeddings (CLIP / SigLIP only)."""
        tok = self.proc(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        f = _tensor(self.model.get_text_features(**tok))
        return torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy()
