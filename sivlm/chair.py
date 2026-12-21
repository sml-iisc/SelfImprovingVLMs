"""CHAIR object-hallucination metric (Rohrbach et al., EMNLP 2018, "Object Hallucination in
Image Captioning"). Re-implementation of the logic in github.com/LisaAnne/Hallucination
(utils/chair.py). The synonym list published with that work is not redistributed here: it is downloaded
once, from a pinned upstream commit, into the cache directory (env SIVLM_CACHE, default ~/.cache/sivlm).

Differences from the original: regex tokenisation + a small rule-based singulariser instead
of nltk + pattern.en. Ground-truth objects per image = COCO instance labels plus objects
mentioned in the 5 reference captions (as in the original).

CHAIR-i = hallucinated object mentions / all object mentions
CHAIR-s = captions with >=1 hallucinated object / all captions
coverage = mentioned GT objects / GT objects (instance labels only); an informativeness proxy
"""

import json
import os
import re
import urllib.request
from collections import defaultdict

SYNONYMS_COMMIT = "6e4d33c4bedf6dfcd24c61bf527f40714717be47"
SYNONYMS_URL = f"https://raw.githubusercontent.com/LisaAnne/Hallucination/{SYNONYMS_COMMIT}/data/synonyms.txt"
SYNONYMS_NAME = "chair_synonyms.txt"


def cache_dir():
    return os.environ.get("SIVLM_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "sivlm")


def synonyms_path():
    """Local path of the CHAIR synonym list, downloading it from the upstream repository on first use."""
    path = os.path.join(cache_dir(), SYNONYMS_NAME)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with urllib.request.urlopen(SYNONYMS_URL, timeout=30) as resp:
            data = resp.read()
    except OSError as err:
        raise RuntimeError(
            f"Could not download the CHAIR synonym list ({err}).\n"
            f"Download it manually and save it as {path}:\n  curl -L {SYNONYMS_URL} -o {path}"
        ) from err
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    return path


DOUBLE = [
    "motor bike",
    "motor cycle",
    "air plane",
    "traffic light",
    "street light",
    "traffic signal",
    "stop light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "suit case",
    "sports ball",
    "baseball bat",
    "baseball glove",
    "tennis racket",
    "wine glass",
    "hot dog",
    "cell phone",
    "mobile phone",
    "teddy bear",
    "hair drier",
    "potted plant",
    "bow tie",
    "laptop computer",
    "stove top oven",
    "home plate",
    "train track",
]
ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal", "cub"]
IRREG = {
    "people": "person",
    "men": "man",
    "women": "woman",
    "children": "child",
    "mice": "mouse",
    "knives": "knife",
    "geese": "goose",
    "teeth": "tooth",
    "feet": "foot",
    "sheep": "sheep",
    "skis": "ski",
    "buses": "bus",
    "glasses": "glass",
    "benches": "bench",
    "sandwiches": "sandwich",
    "couches": "couch",
    "boxes": "box",
    "wives": "wife",
    "scissors": "scissors",
}


class CHAIR:
    def __init__(self, coco_dir, split="val2017"):
        syn = [[w.strip() for w in line.split(",") if w.strip()] for line in open(synonyms_path())]
        self.inv = {w: s[0] for s in syn for w in s}
        self.double = {d: d for d in DOUBLE}
        for a in ANIMALS:
            self.double[f"baby {a}"] = a
            self.double[f"adult {a}"] = a
        for v in ["jet", "train"]:
            self.double[f"passenger {v}"] = v
        self.double.update({"bow tie": "tie", "toilet seat": "toilet", "wine glas": "wine glass"})
        inst = json.load(open(f"{coco_dir}/annotations/instances_{split}.json"))
        caps = json.load(open(f"{coco_dir}/annotations/captions_{split}.json"))
        names = {c["id"]: c["name"] for c in inst["categories"]}
        self.gt_inst = defaultdict(set)
        for a in inst["annotations"]:
            self.gt_inst[a["image_id"]].add(self.inv[names[a["category_id"]]])
        self.gt = {k: set(v) for k, v in self.gt_inst.items()}
        for a in caps["annotations"]:
            self.gt.setdefault(a["image_id"], set()).update(self.objects(a["caption"]))

    def _sing(self, w):
        if w in self.inv or w in IRREG:
            return IRREG.get(w, w)
        for cand in (
            w[:-3] + "y" if w.endswith("ies") else None,
            w[:-2] if w.endswith("es") else None,
            w[:-1] if w.endswith("s") else None,
        ):
            if cand and cand in self.inv:
                return cand
        return w

    def objects(self, caption):
        """COCO categories mentioned in a caption (with the original double-word rules)."""
        words = [self._sing(w) for w in re.findall(r"[a-z]+", caption.lower())]
        out, i = [], 0
        while i < len(words):
            dw = " ".join(words[i : i + 2])
            if dw in self.double:
                out.append(self.double[dw])
                i += 2
            else:
                out.append(words[i])
                i += 1
        if "toilet" in out and "seat" in out:
            out = [w for w in out if w != "seat"]
        return [self.inv[w] for w in out if w in self.inv]

    def score(self, image_ids, captions):
        n_obj = n_hall = n_cap_h = 0
        cov = []
        per = []
        for iid, c in zip(image_ids, captions):
            objs = self.objects(c)
            gt = self.gt.get(iid, set())
            hall = [o for o in objs if o not in gt]
            n_obj += len(objs)
            n_hall += len(hall)
            n_cap_h += bool(hall)
            if self.gt_inst.get(iid):
                cov.append(len(set(objs) & self.gt_inst[iid]) / len(self.gt_inst[iid]))
            per.append({"image_id": iid, "caption": c, "hallucinated": hall})
        return {
            "CHAIRs": n_cap_h / max(1, len(captions)),
            "CHAIRi": n_hall / max(1, n_obj),
            "coverage": sum(cov) / max(1, len(cov)),
            "objects_per_caption": n_obj / max(1, len(captions)),
            "per_caption": per,
        }
