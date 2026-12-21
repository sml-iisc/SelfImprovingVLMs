import numpy as np

from sivlm.chair import CHAIR
from sivlm.metrics import acc_at_B, hard_order, report, shuffle_control


def test_retrieval_perfect_and_shuffled():
    n = 64
    S = np.eye(n) * 10 + np.random.default_rng(0).normal(size=(n, n)) * 0.01
    acc, logpost = acc_at_B(S, 16)
    assert acc == 1.0 and logpost > -0.01
    shuffled = shuffle_control(S, block=32)
    assert acc_at_B(shuffled, 32)[0] < 0.2


def test_report_respects_blocks():
    S = np.full((64, 64), -np.inf)
    for b0 in (0, 32):
        S[b0 : b0 + 32, b0 : b0 + 32] = np.eye(32) * 5
    r = report(S, Bs=(8, 32, 64), block=32)
    assert set(r) == {8, 32} and r[32]["acc"] == 1.0


def test_hard_order_groups_nearest_neighbours():
    rng = np.random.default_rng(0)
    centres = np.eye(4)
    emb = np.concatenate([centres[i] + 0.01 * rng.normal(size=(8, 4)) for i in range(4)])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    order = hard_order(emb, block=8)
    assert sorted(order) == list(range(32))
    for s in range(0, 32, 8):
        assert len({i // 8 for i in order[s : s + 8]}) == 1


def test_chair_flags_hallucinated_objects(mini_coco):
    chair = CHAIR(mini_coco)
    # val image 100 contains a person (category 1); image 101 a dog
    assert chair.objects("Two dogs and a car on the street") == ["dog", "car"]
    r = chair.score([100, 101], ["a person next to a dog", "a dog on a street"])
    assert r["CHAIRs"] == 0.5  # the first description mentions a dog that image 0 does not contain
    assert abs(r["CHAIRi"] - 1 / 3) < 1e-9  # 1 hallucinated mention of 3 object mentions
    assert r["objects_per_caption"] == 1.5
    assert r["per_caption"][0]["hallucinated"] == ["dog"] and r["per_caption"][1]["hallucinated"] == []
