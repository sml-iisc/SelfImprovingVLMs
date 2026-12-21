"""One VLM, two roles: speaker (generates a description of an image) and listener (scores a
description under an image). SmolVLM/Idefics3-style processors.

Images are resized to a fixed square so pixel tensors stack across pairs.
score_matrix gives L[i, j] = sum_t log p(description_i tokens | image_j, prompt).
"""

import contextlib
import copy

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

# LoRA only on the language model (not the vision tower)
LORA_TARGET = r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"

PROMPTS = {
    "short": "Describe this image in one sentence.",
    "detailed": "Describe this image in detail so that it can be told apart from other similar images.",
}


class VLM:
    def __init__(self, name, device="cuda", dtype=torch.bfloat16, side=512, lora_r=0, lora_alpha=None):
        self.proc = AutoProcessor.from_pretrained(name)
        ip = getattr(self.proc, "image_processor", None)
        if ip is not None and hasattr(ip, "do_image_splitting"):
            ip.do_image_splitting = False
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device).eval()
        self.dtype = dtype
        self.tok = self.proc.tokenizer
        self.device, self.side = device, side
        self.lora = lora_r > 0
        if self.lora:
            from peft import LoraConfig, get_peft_model

            cfg = LoraConfig(
                r=lora_r, lora_alpha=lora_alpha or 2 * lora_r, lora_dropout=0.0, target_modules=LORA_TARGET
            )
            self.model = get_peft_model(self.model, cfg)
        gc = self.model.generation_config
        eos = gc.eos_token_id if gc.eos_token_id is not None else self.tok.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0

    def base_ctx(self):
        """Context in which the model acts as the frozen base (LoRA adapter disabled)."""
        return self.model.disable_adapter() if self.lora else contextlib.nullcontext()

    # ---------- tensor-level API used by training ----------
    def prep(self, images, prompt):
        """Per-image processor outputs (prompt ids + pixel tensors), reused for all pairs."""
        text = self._prompt_text(prompt)
        return [self.proc(text=text, images=[self._prep(im)], return_tensors="pt") for im in images]

    @torch.no_grad()
    def sample(self, pre, k, temperature=1.0, max_new_tokens=48, top_p=1.0):
        """k sampled captions per image. Returns list (len = len(pre)*k, image-major) of token-id
        lists, each truncated after the first EOS (EOS kept so the policy learns to stop)."""
        out = []
        for p in pre:
            inp = {kk: v.to(self.device) for kk, v in p.items()}
            inp = {kk: (v.to(self.dtype) if v.is_floating_point() else v) for kk, v in inp.items()}
            g = self.model.generate(
                **inp,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=k,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.pad_id,
            )
            for row in g[:, inp["input_ids"].shape[1] :].tolist():
                ids = []
                for t in row:
                    ids.append(t)
                    if t in self.eos_ids:
                        break
                out.append(ids)
        return out

    def token_logprobs(self, pre, img_idx, cap_ids, grad=False, bs=32):
        """Per-token log p(cap_ids[n] | image img_idx[n]). Returns list of 1-D tensors
        (on device; with grad if grad=True)."""
        out = []
        ctx = contextlib.nullcontext() if grad else torch.no_grad()
        with ctx:
            for s in range(0, len(cap_ids), bs):
                ns = list(range(s, min(len(cap_ids), s + bs)))
                P = pre[img_idx[ns[0]]]["input_ids"].shape[1]
                seqs = [pre[img_idx[n]]["input_ids"][0].tolist() + cap_ids[n] for n in ns]
                T = max(map(len, seqs))
                ids = torch.tensor([x + [self.pad_id] * (T - len(x)) for x in seqs])
                att = torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x in seqs])
                batch = {"input_ids": ids, "attention_mask": att}
                for kk in pre[0]:
                    if kk not in ("input_ids", "attention_mask"):
                        batch[kk] = torch.cat([pre[img_idx[n]][kk] for n in ns])
                batch = {
                    kk: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                    for kk, v in batch.items()
                }
                logits = self.model(**batch).logits[:, P - 1 : -1].float()
                tgt = ids[:, P:].to(self.device)
                lp = torch.log_softmax(logits, -1).gather(-1, tgt[..., None])[..., 0]
                for r, n in enumerate(ns):
                    out.append(lp[r, : len(cap_ids[n])])
        return out

    @torch.no_grad()
    def sample_batched(self, pre, k, temperature=1.0, max_new_tokens=48, top_p=1.0, bs=16):
        """Same as sample() but one generate() call for up to `bs` images (k samples each).
        All prompts have equal length (fixed image size), so no padding is needed."""
        out = []
        for s in range(0, len(pre), bs):
            chunk = pre[s : s + bs]
            inp = {kk: torch.cat([p[kk] for p in chunk]).to(self.device) for kk in chunk[0]}
            inp = {kk: (v.to(self.dtype) if v.is_floating_point() else v) for kk, v in inp.items()}
            g = self.model.generate(
                **inp,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=k,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.pad_id,
            )
            for row in g[:, inp["input_ids"].shape[1] :].tolist():  # image-major: k rows per image
                ids = []
                for t in row:
                    ids.append(t)
                    if t in self.eos_ids:
                        break
                out.append(ids)
        return out

    @torch.no_grad()
    def score_cached(self, pre, cap_ids, bs=64, keep_tokens=None, cands=None):
        """Listener scores with a per-image prefix KV cache: the image + prompt is encoded once
        per image, then all captions are scored as continuations of that cache.
        Returns L [N, B] (sum log p(cap_n | image_j)) and, if keep_tokens is a list of
        (n, j) pairs, a dict {(n, j): per-token logprobs} for those pairs.
        cands: optional list (len N) of image-index lists; only those (n, j) pairs are scored
        (two-stage listener); unscored entries of L are -inf."""
        N, B = len(cap_ids), len(pre)
        L = torch.full((N, B), float("-inf"))
        by_img = None
        if cands is not None:
            by_img = [[] for _ in range(B)]
            for n, cs in enumerate(cands):
                for j in cs:
                    by_img[j].append(n)
        kept = {}
        want = set(keep_tokens or [])
        for j, p in enumerate(pre):
            pending = list(range(N)) if by_img is None else by_img[j]
            if not pending:
                continue
            inp = {kk: v.to(self.device) for kk, v in p.items()}
            inp = {kk: (v.to(self.dtype) if v.is_floating_point() else v) for kk, v in inp.items()}
            o = self.model(**inp, use_cache=True)
            cache, first_lp = o.past_key_values, torch.log_softmax(o.logits[0, -1].float(), -1)
            P = inp["input_ids"].shape[1]
            for s in range(0, len(pending), bs):
                ns = pending[s : s + bs]
                T = max(len(cap_ids[n]) for n in ns)
                ids = torch.tensor([cap_ids[n] + [self.pad_id] * (T - len(cap_ids[n])) for n in ns], device=self.device)
                cmask = torch.tensor(
                    [[1] * len(cap_ids[n]) + [0] * (T - len(cap_ids[n])) for n in ns], device=self.device
                )
                c = copy.deepcopy(cache)
                c.batch_repeat_interleave(len(ns))
                att = torch.cat([torch.ones(len(ns), P, dtype=cmask.dtype, device=self.device), cmask], 1)
                lg = self.model(input_ids=ids, attention_mask=att, past_key_values=c, use_cache=True).logits.float()
                lp = torch.log_softmax(lg[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
                lp = torch.cat([first_lp[ids[:, 0]][:, None], lp], 1) * cmask
                L[ns, j] = lp.sum(1).cpu()
                for r, n in enumerate(ns):
                    if (n, j) in want:
                        kept[(n, j)] = lp[r, : len(cap_ids[n])].clone()
        return L, kept

    # ---------- self prefilter: E5-V-style prompt embeddings (training-free) ----------
    IMG_EMB_PROMPT = "Summarize the above image in one word:"
    TXT_EMB_PROMPT = "<sent>{}</sent>\nSummarize the above sentence in one word:"

    @torch.no_grad()
    def embed_images(self, images, bs=16):
        """Last-token final hidden state after an 'image -> one word' prompt, L2-normalised."""
        pre = self.prep(images, self.IMG_EMB_PROMPT)
        out = []
        for s in range(0, len(pre), bs):
            chunk = pre[s : s + bs]
            inp = {kk: torch.cat([p[kk] for p in chunk]).to(self.device) for kk in chunk[0]}
            inp = {kk: (v.to(self.dtype) if v.is_floating_point() else v) for kk, v in inp.items()}
            h = self.model(**inp, output_hidden_states=True).hidden_states[-1][:, -1].float()
            out.append(torch.nn.functional.normalize(h, dim=-1))
        return torch.cat(out)

    @torch.no_grad()
    def embed_texts(self, texts, bs=64):
        """Last-token final hidden state after a 'sentence -> one word' prompt, L2-normalised."""
        prompts = [
            self.proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": self.TXT_EMB_PROMPT.format(t)}]}],
                add_generation_prompt=True,
            )
            for t in texts
        ]
        out = []
        self.tok.padding_side = "left"  # last position = last real token
        for s in range(0, len(prompts), bs):
            inp = self.tok(prompts[s : s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.device
            )
            h = self.model(**inp, output_hidden_states=True).hidden_states[-1][:, -1].float()
            out.append(torch.nn.functional.normalize(h, dim=-1))
        return torch.cat(out)

    def prefilter_scores(self, images, texts):
        """E[n, j] = cosine(caption n, image j) from the VLM's own prompt embeddings."""
        with self.base_ctx():
            return (self.embed_texts(texts) @ self.embed_images(images).T).cpu()

    def decode(self, cap_ids):
        return [t.strip() for t in self.tok.batch_decode(cap_ids, skip_special_tokens=True)]

    def _prep(self, img):
        return img.resize((self.side, self.side))

    def _prompt_text(self, prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        return self.proc.apply_chat_template(msgs, add_generation_prompt=True)

    @torch.no_grad()
    def describe(self, images, prompt, max_new_tokens=60, sample=False, temperature=1.0, bs=16):
        text = self._prompt_text(prompt)
        out = []
        self.tok.padding_side = "left"
        for s in range(0, len(images), bs):
            ims = [self._prep(i) for i in images[s : s + bs]]
            inp = self.proc(text=[text] * len(ims), images=[[i] for i in ims], return_tensors="pt", padding=True).to(
                self.device, self.dtype
            )
            kw = dict(do_sample=True, temperature=temperature, top_p=1.0) if sample else dict(do_sample=False)
            g = self.model.generate(**inp, max_new_tokens=max_new_tokens, **kw)
            out += [
                t.strip() for t in self.tok.batch_decode(g[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
            ]
        return out

    @torch.no_grad()
    def score_matrix(self, images, captions, prompt, bs=64, block=None):
        """L[i,j]=sum log p(c_i | image_j); also returns token counts n[i].
        If block is set, only entries inside diagonal blocks of that size are computed (rest = -inf)."""
        text = self._prompt_text(prompt)
        N = len(images)
        per = [self.proc(text=text, images=[self._prep(im)], return_tensors="pt") for im in images]
        pix_keys = [k for k in per[0] if k not in ("input_ids", "attention_mask")]
        cap_ids = [self.tok(c, add_special_tokens=False)["input_ids"] for c in captions]
        pad = self.tok.pad_token_id or 0
        L = torch.full((N, N), float("-inf"))
        block = block or N
        for i in range(N):
            lo = (i // block) * block
            hi = min(N, lo + block)
            for s in range(lo, hi, bs):
                js = list(range(s, min(hi, s + bs)))
                seqs = [per[j]["input_ids"][0].tolist() + cap_ids[i] for j in js]
                P = per[0]["input_ids"].shape[1]
                T = max(map(len, seqs))
                ids = torch.tensor([x + [pad] * (T - len(x)) for x in seqs])
                att = torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x in seqs])
                batch = {"input_ids": ids, "attention_mask": att}
                for k in pix_keys:
                    batch[k] = torch.cat([per[j][k] for j in js])
                batch = {
                    k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                    for k, v in batch.items()
                }
                logits = self.model(**batch).logits[:, P - 1 : -1].float()
                tgt = ids[:, P:].to(self.device)
                lp = torch.log_softmax(logits, -1).gather(-1, tgt[..., None])[..., 0]
                lp = (lp * att[:, P:].to(self.device)).sum(1)
                L[i, js] = lp.cpu()
        return L.numpy(), [len(c) for c in cap_ids]
