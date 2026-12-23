"""Check that interrupted sessions can contribute only intact, compatible cases."""

import json

import pytest

from benchmarks.combine import combine
from benchmarks.run import METRICS, save, summarize


def session(path, prompts, threads=4, engine="InferGrain"):
    cases = []
    for length in prompts:
        for count in (16, 32, 64):
            for backend in ("HF", engine):
                for cache in (False, True):
                    config = {
                        "prompt_len": length,
                        "generation_len_requested": count,
                        "generation_len_actual": count,
                        "backend": backend,
                        "cache": cache,
                    }
                    samples = [
                        dict(
                            dict.fromkeys(METRICS, i + 1),
                            trial=i,
                            ids=[2] * count,
                            generation_len_actual=count,
                        )
                        for i in range(5)
                    ]
                    cases.append(
                        {"config": config, "samples": samples, "summary": summarize(samples)}
                    )
    save(
        path,
        {
            "metadata": {"timestamp": path.name, "repeats": 5, "threads": threads},
            "cases": cases,
            "quality": [],
            "passages": [],
            "prompts": [],
            "status": "running",
            "load_ms": {},
            "settings": {},
            "skipped": [],
        },
    )
    return path.with_suffix(".json")


def test_join_sessions(tmp_path):
    a = session(tmp_path / "a", [16, 64], engine="NanoInfer")
    b = session(tmp_path / "b", [128, 256])
    report = combine([a, b])
    assert len(report["cases"]) == 48
    assert [s["timestamp"] for s in report["sessions"]] == ["a", "b"]
    for paths in ([a], [a, a, b]):
        with pytest.raises(ValueError, match="matrix"):
            combine(paths)
    c = session(tmp_path / "c", [128, 256], threads=2)
    with pytest.raises(ValueError, match="incompatible"):
        combine([a, c])


@pytest.mark.parametrize("field", ["ids", "ttft_ms", "generation_len_actual"])
def test_corrupt_sample(tmp_path, field):
    path = session(tmp_path / "bad", [16, 64, 128, 256])
    report = json.loads(path.read_text())
    report["cases"][0]["samples"][4][field] = [] if field == "ids" else 100
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="mismatch"):
        combine([path])
