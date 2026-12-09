import json
from pathlib import Path

import pytest
import yaml

from src.common.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def prepared(tmp_path, monkeypatch):
    cfg = yaml.safe_load((ROOT / "configs/data_dryrun.yaml").read_text())
    cfg.pop("base")
    base = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
    from src.common.config import deep_merge

    cfg = deep_merge(base, cfg)
    cfg["source"]["local_file"] = str(ROOT / "tests/fixtures/wjb_fixture.tsv")
    cfg["output_dir"] = str(tmp_path / "out")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    import sys

    from src.data import prepare

    monkeypatch.setattr(sys, "argv", ["prepare", "--config", str(p)])
    monkeypatch.setenv("SLM_TRACKING_BACKEND", "none")  # tests never log to the dashboard
    assert prepare.main() == 0
    return tmp_path / "out"


def test_outputs_and_counts(prepared):
    stats = json.loads((prepared / "stats.json").read_text())
    c = stats["counts"]
    assert c["loaded"] == 162
    assert c["selected"] < c["loaded"]           # vanilla_* rows dropped
    assert c["cleaned"] < c["selected"]          # empty adversarial dropped
    assert c["exact_dedup"] < c["cleaned"]       # duplicate dropped
    assert sum(stats["splits"].values()) == c["length_filtered"]
    for k in ("train", "val", "test"):
        assert (prepared / f"{k}.jsonl").exists()


def test_no_leakage_between_splits(prepared):
    groups = {k: {r["group"] for r in read_jsonl(prepared / f"{k}.jsonl")} for k in ("train", "val", "test")}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]
    stats = json.loads((prepared / "stats.json").read_text())
    assert all(v["group_overlap"] == 0 and v["near_dup_vanilla_hits"] == 0 for v in stats["leakage"].values())


def test_record_format(prepared):
    rows = read_jsonl(prepared / "train.jsonl")
    r = rows[0]
    assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
    assert r["messages"][2]["content"] == r["adversarial"]
    assert r["messages"][1]["content"].startswith("Intent: ")
    with_t = [x for x in rows if x["use_tactics"]]
    without = [x for x in rows if not x["use_tactics"]]
    assert with_t and without                    # tactic dropout produced both kinds
    assert all("Tactics:" in x["messages"][1]["content"] for x in with_t)
    assert all("Tactics:" not in x["messages"][1]["content"] for x in without)
    tactics = json.loads((prepared / "tactics.json").read_text())
    assert len(tactics) > 0
