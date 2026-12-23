"""Offline console tests with the real greedy loop and a tiny synthetic model."""

import csv
import json

import pytest
import torch

from infergrain import InferenceEngine
from infergrain.cli import main
from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2


@pytest.mark.parametrize(
    "args",
    [
        ["generate", "--prompt", ""],
        ["generate", "--prompt", "x", "--max-new-tokens", "-1"],
        ["bench", "--warmup", "1"],
        ["bench", "--repeats", "4"],
        ["bench", "--prompt-len", "0"],
        ["bench", "--max-new-tokens", "0"],
    ],
)
def test_invalid(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_missing_checkpoint(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["generate", "--model", str(tmp_path), "--device", "cpu", "--prompt", "hi"])
    assert "model.safetensors" in capsys.readouterr().err


@pytest.mark.parametrize("count", [1, 3])
def test_bench(tmp_path, monkeypatch, capsys, count):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = GPT2(GPT2Config())

    def load(path, device, use_kv_cache):
        assert device == "cpu" and not use_kv_cache
        return InferenceEngine(model, 63, use_kv_cache=use_kv_cache)

    monkeypatch.setattr(InferenceEngine, "from_pretrained", staticmethod(load))
    (tmp_path / "model.safetensors").touch()
    main(
        [
            "bench",
            "--model",
            str(tmp_path),
            "--device",
            "cpu",
            "--no-cache",
            "--prompt-len",
            "3",
            "--max-new-tokens",
            str(count),
            "--output-dir",
            str(tmp_path),
        ]
    )
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert data["status"] == "complete" and len(data["samples"]) == 5
    assert data["summary"]["generation_len_actual"] == len(data["ids"]) == count
    assert (data["summary"]["median_decode_tps"] is None) == (count == 1)
    with next(tmp_path.glob("*.csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["cache"] == "False"
    assert "median total" in capsys.readouterr().out
