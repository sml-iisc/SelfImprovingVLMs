"""Third-party listener: SigLIP/SigLIP2 image-text similarity (independent of the speaker)."""

import torch
from transformers import AutoModel, AutoProcessor


def _feat(o):
    # transformers>=5 returns a ModelOutput with .pooler_output; older returns a tensor
    return (o.pooler_output if hasattr(o, "pooler_output") else o).float()


class SigLIP:
    def __init__(self, name, device="cuda"):
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def score_matrix(self, images, captions, bs=64):
        """S[i,j] = logit between caption i and image j. Captions truncated to 64 tokens."""
        im = []
        for s in range(0, len(images), bs):
            x = self.proc(images=images[s : s + bs], return_tensors="pt")["pixel_values"]
            im.append(_feat(self.model.get_image_features(pixel_values=x.to(self.device, torch.float16))))
        tx = []
        for s in range(0, len(captions), bs):
            t = self.proc.tokenizer(
                [c.lower() for c in captions[s : s + bs]],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            tx.append(_feat(self.model.get_text_features(input_ids=t["input_ids"].to(self.device))))
        im, tx = torch.cat(im), torch.cat(tx)
        im, tx = im / im.norm(dim=-1, keepdim=True), tx / tx.norm(dim=-1, keepdim=True)
        return (tx @ im.T * self.model.logit_scale.exp().float() + self.model.logit_bias.float()).cpu().numpy()

    @torch.no_grad()
    def image_embeds(self, images, bs=64):
        out = []
        for s in range(0, len(images), bs):
            x = self.proc(images=images[s : s + bs], return_tensors="pt")["pixel_values"]
            f = _feat(self.model.get_image_features(pixel_values=x.to(self.device, torch.float16)))
            out.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(out).cpu().numpy()
