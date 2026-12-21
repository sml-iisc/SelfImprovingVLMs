import json
import os

import pytest
from PIL import Image


@pytest.fixture
def mini_coco(tmp_path, monkeypatch):
    """A tiny COCO-style tree: 12 train/val images with instance and caption annotations."""
    root = tmp_path / "coco"
    (root / "annotations").mkdir(parents=True)
    cats = [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}, {"id": 3, "name": "car"}]
    for split in ("train2017", "val2017"):
        (root / split).mkdir()
        images, inst, caps = [], [], []
        for i in range(12):
            iid = 100 * (split == "val2017") + i
            Image.new("RGB", (64, 48), (20 * i, 100, 200 - 10 * i)).save(root / split / f"{iid:06d}.jpg")
            images.append({"id": iid, "file_name": f"{iid:06d}.jpg"})
            cat = 1 + i % 3
            inst.append({"image_id": iid, "category_id": cat, "area": 1000 + i, "id": 10 * iid + 1})
            caps.append({"image_id": iid, "id": 10 * iid + 1, "caption": f"a {cats[cat - 1]['name']} on a street"})
        with open(root / "annotations" / f"instances_{split}.json", "w") as fh:
            json.dump({"images": images, "annotations": inst, "categories": cats}, fh)
        with open(root / "annotations" / f"captions_{split}.json", "w") as fh:
            json.dump({"images": images, "annotations": caps}, fh)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "chair_synonyms.txt").write_text("person, people, man, woman\ndog, puppy\ncar, taxi\n")
    monkeypatch.setenv("SIVLM_CACHE", str(cache))
    monkeypatch.setenv("COCO_DIR", str(root))
    import sivlm.coco

    monkeypatch.setattr(sivlm.coco, "COCO_DIR", str(root))
    return str(root)


def pytest_collection_modifyitems(config, items):
    run_models = os.environ.get("SIVLM_RUN_MODEL_TESTS") == "1"
    try:
        import torch

        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False
    skip = pytest.mark.skip(
        reason="model tests need a CUDA GPU, network access to the SmolVLM2 weights and SIVLM_RUN_MODEL_TESTS=1"
    )
    for item in items:
        if "model" in item.keywords and not (run_models and has_gpu):
            item.add_marker(skip)
