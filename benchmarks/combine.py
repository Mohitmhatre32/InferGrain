"""Verify and combine disjoint completed workloads from compatible CPU sessions."""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.run import arguments, save, summarize


def verify(path: Path) -> dict:
    """Reconcile raw samples, summaries and CSV before accepting any workload."""
    report = json.loads(path.read_text(encoding="utf-8"))
    meta = report["metadata"]
    with path.with_suffix(".csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    expected = {}
    variants = set()
    for case, row in zip(report["cases"], rows, strict=True):
        config = case["config"]
        pair = config["prompt_len"], config["generation_len_requested"]
        # Keep original labels intact for CSV verification and provenance.
        backend = config["backend"]
        if backend == "NanoInfer":
            backend = "InferGrain"
        key = (*pair, backend, config["cache"])
        if key in variants:
            raise ValueError(f"duplicate configuration {key}")
        variants.add(key)
        samples = case["samples"]
        if [s["trial"] for s in samples] != list(range(meta["repeats"])):
            raise ValueError(f"incomplete trials {key}")
        for sample in samples:
            ids = sample["ids"]
            if (
                config["generation_len_actual"] != pair[1]
                or sample["generation_len_actual"] != pair[1]
                or len(ids) != pair[1]
                or ids != expected.setdefault(pair, ids)
            ):
                raise ValueError(f"output mismatch {key}")
        summary = summarize(samples)
        fields = meta | config | summary
        if case["summary"] != summary or row != {
            k: "" if v is None else str(v) for k, v in fields.items()
        }:
            raise ValueError(f"summary mismatch {key}")
    if not expected or variants != {
        (*pair, name, cache)
        for pair in expected
        for name in ("HF", "InferGrain")
        for cache in (False, True)
    }:
        raise ValueError("incomplete four-mode workload")
    return report


def combine(paths: list[Path]) -> dict:
    """Preserve per-session timestamps and loading costs without pooling trials."""
    reports = [verify(path) for path in paths]
    first = reports[0]
    shared = first["metadata"].copy()
    del shared["timestamp"]
    cases = []
    sessions = []
    for path, report in zip(paths, reports, strict=True):
        meta = report["metadata"].copy()
        timestamp = meta.pop("timestamp")
        if meta != shared or any(report[k] != first[k] for k in ("quality", "passages", "prompts")):
            raise ValueError(f"incompatible metadata or quality checks in {path}")
        sessions.append(
            {
                "source": path.name,
                "timestamp": timestamp,
                "status": report["status"],
                "load_ms": report["load_ms"],
                "error": report.get("error"),
                "skipped": report["skipped"],
                "settings": report["settings"],
            }
        )
        for case in report["cases"]:
            case["config"].update(timestamp=timestamp, source=path.name)
            cases.append(case)
    defaults = arguments([])
    pairs = [(c["config"]["prompt_len"], c["config"]["generation_len_requested"]) for c in cases]
    wanted = {(p, n) for p in defaults.prompts for n in defaults.outputs}
    if set(pairs) != wanted or len(pairs) != 4 * len(wanted):
        raise ValueError("expected exactly one complete default matrix")
    return {
        "status": "complete",
        "metadata": shared,
        "cases": cases,
        "sessions": sessions,
        "quality": first["quality"],
        "passages": first["passages"],
        "prompts": first["prompts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    result = combine(parser.parse_args().reports)
    base = Path("benchmarks/results") / datetime.now(UTC).strftime("matrix-%Y%m%dT%H%M%S%fZ")
    save(base, result)
    print(base)


if __name__ == "__main__":
    main()
