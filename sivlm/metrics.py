"""Retrieval metrics from a description x image score matrix (diagonal = true pair)."""

import numpy as np


def acc_at_B(S, B, rng=None):
    """S: [N,N] scores, S[i,j] = score of caption i against image j.
    Splits the N items into disjoint random groups of size B; accuracy = fraction of
    captions whose true image is argmax within its group. Also returns mean
    log-posterior of the true image (the reward A without length norm)."""
    N = S.shape[0]
    rng = rng or np.random.default_rng(0)
    perm = rng.permutation(N)
    hits, lps = [], []
    for s in range(0, N - B + 1, B):
        idx = perm[s : s + B]
        sub = S[np.ix_(idx, idx)]
        hits.append((sub.argmax(1) == np.arange(B)).astype(float))
        z = sub - sub.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        lps.append(np.diag(lp))
    return float(np.mean(hits)), float(np.mean(lps))


def report(S, Bs=(2, 4, 8, 16, 32, 64, 128, 256), seeds=5, block=None):
    """If block is set, S is only valid inside diagonal blocks; groups are drawn within blocks."""
    out = {}
    block = block or S.shape[0]
    for B in Bs:
        if B > block:
            continue
        r = []
        for s in range(seeds):
            for b0 in range(0, S.shape[0] - block + 1, block):
                r.append(acc_at_B(S[b0 : b0 + block, b0 : b0 + block], B, np.random.default_rng(s)))
        out[B] = {
            "acc": float(np.mean([a for a, _ in r])),
            "logpost": float(np.mean([lp for _, lp in r])),
            "chance": 1.0 / B,
        }
    return out


def hard_order(emb, block):
    """Greedy ordering so consecutive blocks of `block` items are nearest-neighbour clusters
    (hard-negative batches). emb: [N,D] L2-normalised."""
    N = len(emb)
    sim = emb @ emb.T
    left = set(range(N))
    order = []
    while left:
        seed = min(left)
        cand = sorted(left, key=lambda j: -sim[seed, j])[:block]
        order += cand
        left -= set(cand)
    return order


def shuffle_control(S, block, seed=0):
    """Permute caption rows inside each block: true pairs are destroyed, accuracy must be ~chance."""
    rng = np.random.default_rng(seed)
    out = S.copy()
    for b0 in range(0, S.shape[0] - block + 1, block):
        out[b0 : b0 + block, b0 : b0 + block] = S[b0 : b0 + block, b0 : b0 + block][rng.permutation(block)]
    return out
