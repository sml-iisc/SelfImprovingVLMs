import torch

from sivlm.rewards import (
    contrastive_reward,
    contrastive_reward_two_stage,
    group_advantages,
    length_penalty,
    listener_scores,
    pair_reward,
    select_candidates,
    two_stage_logpost,
)


def make_scores(n=6, b=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = -20 * torch.rand(n, b, generator=g) - 5
    n_tok = torch.randint(5, 30, (n,), generator=g).float()
    true = torch.randint(0, b, (n,), generator=g)
    return L, n_tok, true


def test_contrastive_reward_is_softmax_posterior():
    L, n_tok, true = make_scores()
    r = contrastive_reward(L, n_tok, true, alpha=0.0, tau=10.0)
    post = torch.softmax(L / 10.0, dim=1)
    assert torch.allclose(r, post[torch.arange(len(true)), true])
    lr = contrastive_reward(L, n_tok, true, alpha=0.0, tau=10.0, kind="logprob")
    assert torch.allclose(lr.exp(), r)
    assert ((r > 0) & (r < 1)).all()


def test_length_normalisation():
    L, n_tok, _ = make_scores()
    s = listener_scores(L, n_tok, alpha=1.0, tau=2.0)
    assert torch.allclose(s, L / n_tok[:, None] / 2.0)


def test_pair_reward_ignores_other_images():
    L, n_tok, true = make_scores()
    r = pair_reward(L, n_tok, true, alpha=1.0, tau=1.0)
    L2 = L.clone()
    for n in range(len(true)):
        j = (int(true[n]) + 1) % L.shape[1]
        L2[n, j] -= 5.0
    assert torch.allclose(pair_reward(L2, n_tok, true, alpha=1.0, tau=1.0), r)


def test_group_advantages_baseline_and_std():
    r = torch.tensor([1.0, 2.0, 3.0, 10.0, 10.0, 10.0])
    adv, zero_var = group_advantages(r, 3)
    assert torch.allclose(adv, torch.tensor([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    assert float(zero_var) == 0.5
    adv_std, _ = group_advantages(r, 3, use_std=True)
    assert torch.allclose(adv_std[:3], torch.tensor([-1.0, 0.0, 1.0]), atol=1e-4)  # group std is 1
    assert torch.allclose(adv_std[3:], torch.zeros(3), atol=1e-4)


def test_length_penalty():
    pen = length_penalty(torch.tensor([10.0, 30.0, 40.0]), target=30.0, coef=0.01)
    assert torch.allclose(pen, torch.tensor([0.0, 0.0, -0.1]))


def test_two_stage_equals_exhaustive_when_all_candidates_scored():
    L, n_tok, true = make_scores(n=8, b=6)
    E = torch.randn(8, 6)
    cands, logw = select_candidates(E, true, M=5, R=0)  # M = B - 1: every distractor is a candidate
    full = contrastive_reward(L, n_tok, true, alpha=0.0, tau=10.0)
    two = contrastive_reward_two_stage(L, n_tok, true, cands, logw, alpha=0.0, tau=10.0)
    assert torch.allclose(full, two, atol=1e-6)


def test_two_stage_tail_is_importance_weighted():
    L, n_tok, true = make_scores(n=4, b=10, seed=3)
    E = torch.randn(4, 10)
    gen = torch.Generator().manual_seed(0)
    cands, logw = select_candidates(E, true, M=3, R=2, gen=gen)
    for n, (cs, lw) in enumerate(zip(cands, logw)):
        assert cs[0] == int(true[n]) and len(cs) == 1 + 3 + 2 and len(set(cs)) == len(cs)
        assert torch.all(lw[:4] == 0)
        assert torch.allclose(lw[4:], torch.log(torch.tensor(6.0 / 2.0)))  # 6 non-top distractors, 2 sampled
    lp = two_stage_logpost(L, n_tok, true, cands, logw, alpha=0.0, tau=10.0)
    assert lp.shape == (4,) and (lp <= 0).all()


def test_selected_top_candidates_follow_prefilter_scores():
    E = torch.tensor([[0.1, 0.9, 0.5, 0.7]])
    cands, _ = select_candidates(E, torch.tensor([0]), M=2, R=0)
    assert cands[0] == [0, 1, 3]
