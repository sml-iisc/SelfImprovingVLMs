"""Self-improvement training of a VLM through its own referential game.

The same VLM plays both roles. One step:
  1. sample B images; the speaker (base weights + LoRA adapter) samples K descriptions per image -> B*K descriptions
  2. the listener (the frozen base weights, i.e. the adapter disabled) scores every description against the
     candidate images: L[n, j] = log p(d_n | x_j)
  3. reward = the listener's posterior of the true image among the candidates,
       r_n = softmax_j( L[n, j] / (len_n^alpha * tau) )[true_n]
     (--reward pair: the own-image score only, no contrast; --reward_kind logprob: log-posterior)
  4. advantage = reward - mean reward of the K descriptions of the same image (optionally / group std)
  5. update: REINFORCE (one on-policy gradient step per batch) or GRPO (clipped token-ratio surrogate,
     several passes over minibatches of the same batch), plus a KL anchor beta * KL(pi || base).
Everything is logged to <output_dir>/<name>/log.jsonl; LoRA checkpoints go to <output_dir>/<name>/lora_step<N>.

Usage:  python -m sivlm.train --config configs/reinforce_base.yaml [--name my_run] [--steps 200 ...]
Config files are plain YAML dictionaries of the options below; command-line flags override them.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from sivlm.coco import COCOSampler, load_coco_same_category
from sivlm.metrics import report
from sivlm.rewards import (
    contrastive_reward,
    contrastive_reward_two_stage,
    group_advantages,
    length_penalty,
    pair_reward,
    select_candidates,
)
from sivlm.vlm import PROMPTS, VLM

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML file with default values for the options below")
    ap.add_argument(
        "--model", default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct", help="speaker = listener base model"
    )
    ap.add_argument(
        "--siglip",
        default="google/siglip2-so400m-patch16-256",
        help="independent evaluator used for the held-out retrieval accuracy ('' to disable)",
    )
    ap.add_argument("--name", default="run", help="run name (sub-directory of --output_dir)")
    ap.add_argument("--output_dir", default=os.environ.get("OUTPUT_DIR", "runs"), help="where runs are written")
    ap.add_argument("--train_split", default="train2017", choices=["train2017", "val2017"])
    ap.add_argument(
        "--batching",
        default="random",
        choices=["random", "category", "nn"],
        help="candidate-set construction: random images; images sharing a dominant COCO category; "
        "or a seed image plus its nearest neighbours in SigLIP image-embedding space (--nn_pool)",
    )
    ap.add_argument("--nn_pool", type=int, default=20000, help="nn batching: size of the embedded random training pool")
    ap.add_argument(
        "--nn_topk",
        type=int,
        default=0,
        help="nn batching: draw the B-1 distractors from the top-k neighbours (0 = exactly the B-1 nearest)",
    )
    ap.add_argument("--B", type=int, default=8, help="images per step (candidate set of the listener)")
    ap.add_argument("--K", type=int, default=5, help="descriptions sampled per image (the group)")
    ap.add_argument(
        "--reward",
        default="contrastive",
        choices=["contrastive", "pair"],
        help="contrastive: posterior of the true image; pair: own-image score only (baseline)",
    )
    ap.add_argument(
        "--reward_kind",
        default="prob",
        choices=["prob", "logprob"],
        help="contrastive reward as posterior probability or log-posterior",
    )
    ap.add_argument(
        "--logp_floor",
        type=float,
        default=None,
        help="clamp the reward from below (use with --reward_kind logprob), e.g. -log(B)",
    )
    ap.add_argument("--alpha", type=float, default=1.0, help="length-normalisation exponent of the listener score")
    ap.add_argument("--tau", type=float, default=1.0, help="listener softmax temperature")
    ap.add_argument("--len_penalty", type=float, default=0.0, help="reward -= coef * max(0, tokens - len_target)")
    ap.add_argument(
        "--len_target", type=float, default=30.0, help="length (tokens, incl. EOS) before the penalty starts"
    )
    ap.add_argument("--adv_std", action="store_true", help="divide advantages by the group standard deviation")
    ap.add_argument(
        "--algo",
        default="reinforce",
        choices=["reinforce", "grpo"],
        help="reinforce: one plain policy-gradient step per batch; grpo: clipped token-ratio surrogate, "
        "--ppo_epochs passes over --n_minibatch minibatches of each sampled batch",
    )
    ap.add_argument("--ppo_epochs", type=int, default=2, help="grpo: passes over each sampled batch")
    ap.add_argument("--n_minibatch", type=int, default=1, help="grpo: optimizer steps per pass")
    ap.add_argument("--clip_eps", type=float, default=0.2, help="grpo: ratio clip range [1-eps, 1+eps]")
    ap.add_argument("--beta", type=float, default=0.02, help="KL(pi || base) coefficient")
    ap.add_argument(
        "--kl_mode",
        default="k3",
        choices=["k3", "reward"],
        help="k3: per-token k3 penalty in the loss; reward: r -= beta * log(pi/base) of the sequence",
    )
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr_decay_steps", type=int, default=0, help="linear LR decay to 0 at this step (0 = constant)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0, help="speaker sampling temperature")
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--micro_bs", type=int, default=20, help="descriptions per backward pass")
    ap.add_argument(
        "--topm", type=int, default=0, help="two-stage listener: exact-score only the top-M candidate images (0 = all)"
    )
    ap.add_argument(
        "--tail", type=int, default=0, help="two-stage listener: extra random tail candidates (importance-weighted)"
    )
    ap.add_argument(
        "--prefilter",
        default="self",
        choices=["self", "siglip"],
        help="two-stage listener, stage 1: the VLM's own prompt embeddings, or SigLIP",
    )
    ap.add_argument("--score_bs", type=int, default=64, help="descriptions per cached-prefix listener forward")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--eval_n", type=int, default=256, help="held-out COCO val2017 images for the periodic evaluation")
    ap.add_argument("--eval_block", type=int, default=32, help="candidate-set size of the held-out evaluation")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bf16", choices=sorted(DTYPES), help="fp16 on GPUs without bf16")
    return ap


def parse_args(argv=None):
    ap = build_parser()
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        import yaml

        with open(pre.config) as fh:
            cfg = yaml.safe_load(fh) or {}
        unknown = set(cfg) - {a.dest for a in ap._actions}
        if unknown:
            ap.error(f"unknown keys in {pre.config}: {sorted(unknown)}")
        ap.set_defaults(**cfg)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    out_dir = os.path.join(a.output_dir, a.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(vars(a), fh, indent=1)
    logf = open(os.path.join(out_dir, "log.jsonl"), "a")
    prompt = PROMPTS["short"]

    vlm = VLM(a.model, lora_r=a.lora_r, dtype=DTYPES[a.dtype])
    vlm.model.print_trainable_parameters()
    params = [p for p in vlm.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = (
        torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / a.lr_decay_steps))
        if a.lr_decay_steps > 0
        else None
    )

    # held-out evaluation: COCO val2017 same-category blocks; training never sees these images
    eval_data = load_coco_same_category(a.eval_n, a.eval_block, seed=123)
    exclude = {d["id"] for d in eval_data} if a.train_split == "val2017" else set()
    sampler = COCOSampler(a.train_split, a.batching, exclude=exclude, seed=a.seed)
    sig = None
    if a.siglip:
        from sivlm.siglip import SigLIP

        sig = SigLIP(a.siglip)
    if a.batching == "nn":
        assert sig is not None, "nn batching needs --siglip"
        sampler.build_nn_pool(sig, a.nn_pool, cache=os.path.join(a.output_dir, f"nn_pool_{a.nn_pool}.npz"))

    def evaluate(step):
        from pycocoevalcap.cider.cider import Cider

        vlm.model.eval()
        ims = [d["image"] for d in eval_data]
        caps = vlm.describe(ims, prompt, max_new_tokens=a.max_new_tokens)  # greedy, adapter on
        cap_ids = [vlm.tok(c, add_special_tokens=False)["input_ids"] or [vlm.pad_id] for c in caps]
        n_tok = [len(c) for c in cap_ids]
        L = np.full((len(ims), len(ims)), -np.inf)
        with vlm.base_ctx():  # independent of training: score with the frozen base listener
            for b0 in range(0, len(ims), a.eval_block):
                sl = slice(b0, b0 + a.eval_block)
                Lb, _ = vlm.score_cached(vlm.prep(ims[sl], prompt), cap_ids[sl], bs=a.score_bs)
                L[sl, sl] = Lb.numpy()
        r = {"step": step, "eval": True}
        base = report(L, Bs=(a.eval_block,), block=a.eval_block)[a.eval_block]
        norm = report(L / np.array(n_tok, float)[:, None], Bs=(a.eval_block,), block=a.eval_block)[a.eval_block]
        r["base_listener_acc"], r["base_listener_logpost_norm"] = base["acc"], norm["logpost"]
        if sig:
            sg = report(sig.score_matrix(ims, caps), Bs=(a.eval_block,), block=a.eval_block)[a.eval_block]
            r["siglip_acc"], r["siglip_logpost"] = sg["acc"], sg["logpost"]
        gts = {i: [x.lower() for x in d["refs"]] for i, d in enumerate(eval_data)}
        res = {i: [c.lower() if c else "."] for i, c in enumerate(caps)}
        r["cider"] = float(Cider().compute_score(gts, res)[0])
        words = [c.split() for c in caps]
        r["mean_words"] = float(np.mean([len(w) for w in words]))
        bigrams = [tuple(w[i : i + 2]) for w in words for i in range(len(w) - 1)]
        r["distinct2"] = len(set(bigrams)) / max(1, len(bigrams))
        r["unique_caption_frac"] = len(set(caps)) / len(caps)
        r["examples"] = [f"[{eval_data[i]['cat']}] {caps[i]}" for i in range(0, len(caps), a.eval_block)][:6]
        vlm.model.train()
        return r

    def log(r):
        logf.write(json.dumps(r) + "\n")
        logf.flush()
        keys = [k for k in r if k not in ("examples",)]
        print(" ".join(f"{k}={r[k]:.4g}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in keys), flush=True)
        for e in r.get("examples", []):
            print("   ", e[:160], flush=True)

    gen = torch.Generator().manual_seed(a.seed)
    if a.topm > 0 and a.prefilter == "siglip":
        assert sig is not None, "the SigLIP prefilter needs --siglip"
        print("NOTE: SigLIP is used as the prefilter, so its held-out accuracy is not fully independent", flush=True)
    log(evaluate(0))
    vlm.model.train()
    for step in range(1, a.steps + 1):
        t0 = time.time()
        _, imgs = sampler.sample(a.B, a.nn_topk) if a.batching == "nn" else sampler.sample(a.B)
        pre = vlm.prep(imgs, prompt)
        vlm.model.eval()
        t1 = time.time()
        caps = vlm.sample_batched(pre, a.K, a.temperature, a.max_new_tokens)  # B*K, image-major
        true = torch.arange(a.B).repeat_interleave(a.K)
        N = len(caps)
        t_samp = time.time() - t1
        t1 = time.time()
        # listener: every description vs the candidate images, with a per-image prefix KV cache
        true_pairs = [(n, int(true[n])) for n in range(N)]
        cands = logw = None
        if a.topm > 0 and a.reward == "contrastive":
            # stage 1: a cheap scorer picks which distractors get exact generative scores
            E = (
                vlm.prefilter_scores(imgs, vlm.decode(caps))
                if a.prefilter == "self"
                else torch.tensor(sig.score_matrix(imgs, vlm.decode(caps)))
            )
            cands, logw = select_candidates(E, true, a.topm, a.tail, gen)
        with vlm.base_ctx():
            L, kept = vlm.score_cached(pre, caps, bs=a.score_bs, keep_tokens=true_pairs, cands=cands)
        ref = [kept[p] for p in true_pairs]  # frozen listener == KL reference
        t_score = time.time() - t1
        n_tok = torch.tensor([len(c) for c in caps], dtype=torch.float)
        if a.reward == "contrastive" and cands is not None:
            R = contrastive_reward_two_stage(L, n_tok, true, cands, logw, a.alpha, a.tau, a.reward_kind)
        elif a.reward == "contrastive":
            R = contrastive_reward(L, n_tok, true, a.alpha, a.tau, a.reward_kind)
        else:
            R = pair_reward(L, n_tok, true, a.alpha, a.tau)
        if a.logp_floor is not None:
            R = R.clamp(min=a.logp_floor)
        R_con = R
        R_len = length_penalty(n_tok, a.len_target, a.len_penalty)
        if a.len_penalty:
            R = R + R_len
        trunc = float(np.mean([int(c[-1]) not in vlm.eos_ids for c in caps]))
        # sequence-level log-ratio log pi(d|x) - log ref(d|x) on the sampled descriptions (no grad)
        vlm.model.eval()
        pol0 = vlm.token_logprobs(pre, true.tolist(), caps, grad=False, bs=64)
        lr_seq = torch.tensor([float((p_ - r_).sum()) for p_, r_ in zip(pol0, ref)])
        if a.kl_mode == "reward":
            R = R - a.beta * lr_seq
        A, zero_var = group_advantages(R, a.K, a.adv_std)
        vlm.model.train()
        old = [p_.detach() for p_ in pol0]  # behaviour-policy token log-probs (pi_old)
        klw = a.beta if a.kl_mode == "k3" else 0.0
        if a.algo == "reinforce":
            passes, mbs = 1, [list(range(N))]
        else:
            perm = torch.randperm(N, generator=gen).tolist()
            mbs = [sorted(perm[i :: a.n_minibatch]) for i in range(a.n_minibatch)]
            passes = a.ppo_epochs
        pg_sum, kl_sum, clip_sum, ratio_dev, n_upd, gnorm = 0.0, 0.0, 0.0, 0.0, 0, 0.0
        for ep in range(passes):
            for mb in mbs:
                opt.zero_grad(set_to_none=True)
                mb_tok = float(n_tok[mb].sum())
                for s in range(0, len(mb), a.micro_bs):
                    ns = mb[s : s + a.micro_bs]
                    pol = vlm.token_logprobs(
                        pre, [int(true[n]) for n in ns], [caps[n] for n in ns], grad=True, bs=a.micro_bs
                    )
                    loss = 0.0
                    for lp, n in zip(pol, ns):
                        d = ref[n] - lp
                        kl = (torch.exp(d) - d - 1).sum()  # k3 estimator
                        if a.algo == "reinforce":
                            pg = -float(A[n]) * lp.sum()
                        else:
                            ratio = torch.exp(lp - old[n])  # per-token pi_theta / pi_old
                            s1 = ratio * float(A[n])
                            s2 = torch.clamp(ratio, 1 - a.clip_eps, 1 + a.clip_eps) * float(A[n])
                            pg = -torch.min(s1, s2).sum()
                            with torch.no_grad():
                                clip_sum += float(((ratio - 1).abs() > a.clip_eps).float().sum())
                                ratio_dev += float((ratio - 1).abs().sum())
                        loss = loss + (pg + klw * kl) / mb_tok
                        if ep == 0:
                            pg_sum += float(-A[n] * lp.detach().sum())
                            kl_sum += float(kl.detach())
                    loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                opt.step()
                n_upd += 1
        if sched is not None:
            sched.step()
        total_tok = float(n_tok.sum())
        upd_tok = total_tok * passes
        with torch.no_grad():
            acc = float((L.argmax(1) == true).float().mean())  # over scored candidates only if two-stage
        log(
            {
                "step": step,
                "reward": float(R.mean()),
                "reward_std": float(R.std()),
                "r_con": float(R_con.mean()),
                "r_len": float(R_len.mean()),
                "trunc_frac": trunc,
                "r_con_gstd": float(R_con.view(-1, a.K).std(1).mean()),
                "listener_acc": acc,
                "zero_var_groups": float(zero_var),
                "kl_per_tok": kl_sum / total_tok,
                "kl_seq": float(lr_seq.mean()),
                "lr": opt.param_groups[0]["lr"],
                "pg": pg_sum / total_tok,
                "gnorm": gnorm,
                "clip_frac": clip_sum / upd_tok,
                "ratio_dev": ratio_dev / upd_tok,
                "n_updates": n_upd,
                "cap_tokens": float(n_tok.mean()),
                "sec": time.time() - t0,
                "t_sample": t_samp,
                "t_score": t_score,
                "sample": vlm.decode([caps[0]])[0][:120],
            }
        )
        if step % a.eval_every == 0 or step == a.steps:
            log(evaluate(step))
        if step % a.save_every == 0 or step == a.steps:
            vlm.model.save_pretrained(f"{out_dir}/lora_step{step}")


if __name__ == "__main__":
    main()
