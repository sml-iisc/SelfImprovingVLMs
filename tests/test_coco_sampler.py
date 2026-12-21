import numpy as np

from sivlm.coco import COCOSampler, load_coco_same_category


def test_category_batches_share_dominant_category(mini_coco):
    s = COCOSampler("train2017", "category", seed=0)
    ids, ims = s.sample(4)
    assert len(ids) == len(ims) == 4 and len({i % 3 for i in ids}) == 1


def test_random_batches_are_distinct(mini_coco):
    ids, _ = COCOSampler("train2017", "random", seed=1).sample(8)
    assert len(set(ids)) == 8


def test_nn_batches_contain_seed_and_nearest_neighbours(mini_coco):
    s = COCOSampler("train2017", "nn", seed=0)
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 16))
    emb = np.concatenate([centres[i % 3] + 0.01 * rng.normal(size=(1, 16)) for i in range(12)]).astype("float32")
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    s.nn_ids, s.nn_emb = list(range(12)), emb
    ids, ims = s.sample(4)
    assert len(ids) == len(set(ids)) == 4 and len(ims) == 4
    assert len({i % 3 for i in ids}) == 1  # the 3 nearest neighbours of an image are its cluster mates


def test_same_category_eval_blocks(mini_coco):
    data = load_coco_same_category(8, 4, seed=0, split="val2017")
    assert len(data) == 8
    assert len({d["cat"] for d in data[:4]}) == 1 and len({d["cat"] for d in data[4:]}) == 1
    assert all(d["refs"] for d in data)
