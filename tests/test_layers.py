import json

import pytest
import torch
from conftest import tiny_model

from callerid.report import layers


def save(model, path, run: str, epoch: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": {"run": run, "front_end": "tiny"}, "epoch": epoch}, path)


@pytest.fixture
def ckpts(tmp_path):
    learned = tiny_model()
    with torch.no_grad():
        learned.layer_logits.copy_(torch.tensor([0.0, 2.0, -1.0]))
    save(learned, tmp_path / "ck" / "r_learned" / "best.pt", "r_learned")
    save(tiny_model(layer_weighting=False), tmp_path / "ck" / "r_last" / "best.pt", "r_last")
    (tmp_path / "ck" / "r_empty").mkdir()
    return tmp_path, learned


def test_checkpoint_layers_matches_model(ckpts):
    tmp_path, model = ckpts
    rep = layers.checkpoint_layers(tmp_path / "ck" / "r_learned" / "best.pt")
    assert rep["n_states"] == 3 and rep["epoch"] == 3 and rep["front_end"] == "tiny"
    assert rep["layer_weights"] == pytest.approx(model.layer_weights.tolist())
    assert sum(rep["layer_weights"]) == pytest.approx(1.0)
    assert rep["top_layers"] == [1, 0, 2] and rep["uniform"] == pytest.approx(1 / 3)
    assert layers.checkpoint_layers(tmp_path / "ck" / "r_last" / "best.pt") is None


def test_main_writes_json_and_plot(ckpts, capsys):
    tmp_path, _ = ckpts
    plot = tmp_path / "plots" / "layer_weights.png"
    argv = ["--checkpoints", str(tmp_path / "ck"), "--raw", str(tmp_path / "raw"), "--plot", str(plot)]
    reports = layers.main(argv)
    assert [r["run"] for r in reports] == ["r_learned"]
    saved = json.loads((tmp_path / "raw" / "layer_weights_r_learned.json").read_text())
    assert saved["layer_weights"] == pytest.approx(reports[0]["layer_weights"])
    assert not (tmp_path / "raw" / "layer_weights_r_last.json").exists()
    assert plot.stat().st_size > 0
    assert "r_last: no layer_logits" in capsys.readouterr().out
    assert layers.main([*argv, "--runs", "r_last"]) == []
