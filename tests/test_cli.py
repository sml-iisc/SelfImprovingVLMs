import importlib
import json
import pathlib

import pytest
import yaml

from sivlm.train import build_parser, parse_args

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULES = [
    "train",
    "evaluate",
    "matched_chair",
    "matched_siglip",
    "difficulty",
    "quintiles",
    "frontier",
    "hallucination_frontier",
    "tables",
]


@pytest.mark.parametrize("module", MODULES)
def test_help_exits_cleanly(module, capsys):
    with pytest.raises(SystemExit) as e:
        importlib.import_module(f"sivlm.{module}").main(["--help"])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out


@pytest.mark.parametrize("config", sorted(p.name for p in (ROOT / "configs").glob("*.yaml")))
def test_configs_parse_and_use_known_options(config):
    a = parse_args(["--config", str(ROOT / "configs" / config)])
    assert a.name == config[: -len(".yaml")]
    assert a.steps == 200 and a.B == 32 and a.K == 5 and a.seed == 0
    assert a.algo in ("reinforce", "grpo")


def test_command_line_overrides_config(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"name": "x", "steps": 10, "beta": 0.5}))
    a = parse_args(["--config", str(cfg), "--steps", "3"])
    assert (a.name, a.steps, a.beta) == ("x", 3, 0.5)


def test_unknown_config_key_is_an_error(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"not_an_option": 1}))
    with pytest.raises(SystemExit):
        parse_args(["--config", str(cfg)])
    assert "not_an_option" in capsys.readouterr().err


def test_every_documented_option_has_a_default():
    ns = build_parser().parse_args([])
    assert ns.reward == "contrastive" and ns.algo == "reinforce" and ns.logp_floor is None
    json.dumps(vars(ns))  # the run config is written as JSON
