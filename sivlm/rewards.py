"""Rewards for sampled descriptions given the listener's log-likelihoods.

L[n, j] = sum_t log p(description_n | image_j) under the listener, n_tok[n] = description length (tokens),
true[n] = index of the image description n was generated from.
"""

import torch


def listener_scores(L, n_tok, alpha=1.0, tau=1.0):
    """Length-normalised score s[n,j] = L[n,j] / n_tok[n]^alpha / tau."""
    return L / n_tok[:, None].clamp(min=1) ** alpha / tau


def contrastive_reward(L, n_tok, true, alpha=1.0, tau=1.0, kind="prob"):
    """Referential-game reward: listener posterior of the true image among the candidate images.
    kind='prob' -> p(true | caption) in [0,1]; 'logprob' -> log p(true | caption)."""
    lp = torch.log_softmax(listener_scores(L, n_tok, alpha, tau), dim=1)
    r = lp[torch.arange(len(true)), true]
    return r.exp() if kind == "prob" else r


def pair_reward(L, n_tok, true, alpha=1.0, tau=1.0):
    """Non-contrastive baseline: the listener's score of the description under its own image only.
    There are no negatives, so generic high-likelihood descriptions are rewarded."""
    return listener_scores(L, n_tok, alpha, tau)[torch.arange(len(true)), true]


def group_advantages(r, k, use_std=False, eps=1e-6):
    """r: [B*k] image-major. Baseline = mean of the k captions of the same image."""
    g = r.view(-1, k)
    a = g - g.mean(1, keepdim=True)
    if use_std:
        a = a / (g.std(1, keepdim=True) + eps)
    zero_var = (g.std(1) < 1e-6).float().mean()
    return a.view(-1), zero_var


# ---------------- two-stage listener ----------------


def select_candidates(E, true, M, R=0, gen=None):
    """E: [N, B] cheap prefilter scores (e.g. SigLIP). For each caption n returns
    cands[n] = [true, top-M distractors by E, R random tail distractors] and
    logw[n] = log importance weights (0 for true/top-M; log(|tail|/R) for tail samples, so
    sum_k w_k exp(s_k) is an unbiased estimate of the full softmax normaliser)."""
    N, B = E.shape
    cands, logw = [], []
    for n in range(N):
        t = int(true[n])
        order = [int(j) for j in torch.argsort(E[n], descending=True) if int(j) != t]
        top, rest = order[:M], order[M:]
        tail = []
        if R > 0 and rest:
            idx = torch.randperm(len(rest), generator=gen)[:R]
            tail = [rest[int(i)] for i in idx]
        w_tail = torch.log(torch.tensor(len(rest) / max(1, len(tail)), dtype=torch.float))
        cands.append([t] + top + tail)
        logw.append(torch.cat([torch.zeros(1 + len(top)), w_tail.repeat(len(tail))]))
    return cands, logw


def two_stage_logpost(L, n_tok, true, cands, logw, alpha=1.0, tau=1.0):
    """log p(true | caption) using only the scored candidates (+ weighted tail)."""
    S = listener_scores(L, n_tok, alpha, tau)
    out = []
    for n, (cs, lw) in enumerate(zip(cands, logw)):
        s = S[n, cs]
        out.append(s[0] - torch.logsumexp(s + lw, 0))
    return torch.stack(out)


def contrastive_reward_two_stage(L, n_tok, true, cands, logw, alpha=1.0, tau=1.0, kind="prob"):
    r = two_stage_logpost(L, n_tok, true, cands, logw, alpha, tau)
    return r.exp().clamp(max=1.0) if kind == "prob" else r


def length_penalty(n_tok, target, coef):
    """-coef per token beyond target (0 below target)."""
    return -coef * (n_tok - target).clamp(min=0)
