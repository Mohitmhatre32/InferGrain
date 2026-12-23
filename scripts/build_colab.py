"""Regenerate the standalone notebook from an explicit list of project files."""

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(wheel: Path | None = None) -> dict:
    sources = [
        "pyproject.toml",
        "LICENSE",
        "README.md",
        "src/infergrain/__init__.py",
        "src/infergrain/__main__.py",
        "src/infergrain/cli.py",
        "src/infergrain/config.py",
        "src/infergrain/device.py",
        "src/infergrain/engine.py",
        "src/infergrain/generation.py",
        "src/infergrain/loader.py",
        "src/infergrain/cache/kv.py",
        "src/infergrain/models/gpt2.py",
        "src/infergrain/quantization/int4.py",
        "src/infergrain/quantization/int8.py",
    ]
    payload = {p: (ROOT / p).read_text(encoding="utf-8") for p in sources}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", *sources], cwd=ROOT):
        commit += " (modified)"
    cells = []

    def add(text: str, *, markdown: bool = False) -> None:
        cell = {
            "cell_type": "markdown" if markdown else "code",
            "metadata": {},
            "id": f"infergrain-{len(cells)}",
            "source": text.strip().splitlines(True),
        }
        if not markdown:
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add(
        """# InferGrain · Linux and CUDA validation
**Phase 4C** · Run the six code cells in order in a fresh hosted GPU runtime.
Select **Runtime → Change runtime type → GPU** before starting. No Drive mount,
GitHub repository or API key is required. This notebook contains project source.
Keep it private. Cell 3 fetches about 551 MB from the public GPT-2 repository.

If a cell fails, stop and read the error. Run cell 6 for any available diagnostics.
The comparison uses the hosted CPU and GPU, not your Windows PC.""",
        markdown=True,
    )

    add(
        """# 1. Verify Linux, Python and a working CUDA allocation.
import csv, hashlib, json, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path
from statistics import median
from time import perf_counter
import torch

assert sys.platform == "linux", "Connect to a hosted Linux runtime."
assert sys.version_info >= (3, 11), "Python 3.11+ required"
root = Path(tempfile.mkdtemp(prefix="infergrain-"))
out = root / "results"
out.mkdir()
gpu = torch.cuda.is_available()
meta = dict(os=platform.platform(), python=platform.python_version(), torch=torch.__version__,
            cuda=torch.version.cuda, gpu=None, gpu_driver=None, cpu=platform.processor(),
            git=COMMIT, dtype="float32", batch=1, seed=42, quantization=None,
            timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat())
for line in Path("/proc/cpuinfo").read_text().splitlines():
    if line.startswith("model name"):
        meta["cpu"] = line.split(":", 1)[1].strip()
        break
report = dict(metadata=meta, status="hardware checked", checks=[], cases=[])
def checkpoint():
    (out/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False))

if gpu:
    meta["gpu"] = torch.cuda.get_device_name()
    if shutil.which("nvidia-smi"):
        meta["gpu_driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    assert torch.ones(1, device="cuda").item() == 1
else:
    print("CPU only. Switch to a GPU runtime and restart at cell 1 for full validation.")
print(meta)
checkpoint()""".replace("COMMIT", repr(commit))
    )

    if wheel:
        with zipfile.ZipFile(wheel) as archive:
            for name in sources:
                if name.startswith("src/"):
                    content = archive.read(name[4:]).decode().replace("\r\n", "\n")
                    if content != payload[name]:
                        raise ValueError(f"Rebuild wheel. Source mismatch in {name}")
        data = wheel.read_bytes()
        cells[0]["source"] = [
            line.replace("Phase 4C", "Wheel validation").replace("project source", "the wheel")
            for line in cells[0]["source"]
        ]
        cells[1]["source"].append('\nassert gpu, "Select a GPU runtime and restart."\n')
        install = f"""# 2. Verify and install the embedded wheel in this temporary runtime.
import base64
project = root / {wheel.name!r}
project.write_bytes(base64.b64decode({base64.b64encode(data).decode()!r}, validate=True))
meta["wheel"] = project.name
meta["wheel_sha256"] = hashlib.sha256(project.read_bytes()).hexdigest()
assert meta["wheel_sha256"] == {hashlib.sha256(data).hexdigest()!r}
checkpoint()
"""
    else:
        install = """# 2. Write only the embedded package sources and install in this temporary runtime.
source = PAYLOAD
project = root / "project"
for name, content in source.items():
    path = project / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
""".replace("PAYLOAD", json.dumps(payload, ensure_ascii=True))
    add(install + """
assert "infergrain" not in sys.modules, "Restart in a fresh session to avoid stale imports."
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--force-reinstall",
                "--no-deps", str(project)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "transformers>=4.50",
                "safetensors>=0.4", "numpy>=1.26", "psutil>=5.9"], check=True)
import infergrain, transformers, psutil
from infergrain import InferenceEngine
from infergrain.config import GPT2Config
from infergrain.models.gpt2 import GPT2
from infergrain.cache.kv import KVCache
meta["transformers"] = transformers.__version__
torch.manual_seed(42)
torch.set_num_threads(min(4, os.cpu_count() or 1))
meta["threads"] = torch.get_num_threads()
torch.set_float32_matmul_precision("highest")
tiny = GPT2(GPT2Config()).eval()
scores = tiny(torch.tensor([[1,2,3,4]]))
assert scores.shape == (1,4,64) and torch.isfinite(scores).all()
print("Linux package smoke test PASS", infergrain.__file__, scores.shape)
report["status"] = "Linux smoke test passed"
checkpoint()"""
    )

    add("""# 3. Running this cell downloads the public GPT-2 Small files into temporary storage.
from huggingface_hub import snapshot_download
weights = root / "gpt2"
meta.update(model="openai-community/gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e")
snapshot_download(meta["model"], revision=meta["revision"], local_dir=weights, token=False,
                  allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                                  "tokenizer_config.json", "vocab.json", "merges.txt"])
file = weights / "model.safetensors"
meta["weight_bytes"] = file.stat().st_size
with file.open("rb") as f:
    meta["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
assert meta["sha256"] == "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
engines = {}
report["load_ms"] = {}
for name in (["cpu","cuda"] if gpu else ["cpu"]):
    start = perf_counter()
    engine = InferenceEngine.from_pretrained(weights, device="auto" if name=="cuda" else "cpu")
    if name=="cuda":
        torch.cuda.synchronize()
    assert engine.device.type == name, f"Expected {name}, got {engine.device}"
    assert engine.model.wte.weight is engine.model.lm_head.weight
    engines[name] = engine
    report["load_ms"][name] = (perf_counter()-start)*1000
    print("Loaded", engine.device)
report["status"] = "models loaded"
checkpoint()""")

    add("""# 4. Compare all prompt logits and eight fixed greedy outputs per prompt.
@torch.inference_mode()
def check():
    for text in ["The capital of France is", "2 + 2 =", "Hello, world!\\nHow are you?"]:
        cpu = engines["cpu"]
        ids = cpu.tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
        baseline = cpu.model(ids)
        cpu.use_kv_cache = False
        expected = cpu.generate_ids(ids[0].tolist(), 8, stop_on_eos=False).token_ids
        for name, engine in engines.items():
            for cached in (False, True):
                engine.use_kv_cache = cached
                inputs = ids.to(engine.device)
                if cached:
                    state = KVCache()
                    actual = torch.cat([engine.model(x, cache=state) for x in inputs.chunk(2,1)],1)
                    assert state.length == ids.size(1)
                    assert all(t.device == engine.device for pair in state.layers for t in pair)
                else:
                    actual = engine.model(inputs)
                actual = actual.cpu()
                diff = (actual - baseline).abs()
                output = engine.generate_ids(ids[0].tolist(), 8, stop_on_eos=False).token_ids
                row = dict(prompt=text, device=name, cache=cached, max_abs=diff.max().item(),
                           mean_abs=diff.mean().item(), expected=expected, actual=output,
                           close=torch.allclose(actual,baseline,rtol=1e-4,atol=1e-4),
                           same_ids=output==expected)
                report["checks"].append(row)
                print(name, cached, repr(text), "max error", row["max_abs"], "IDs match", row["same_ids"])
                checkpoint()

report.update(status="checking parity", checks=[], cases=[])
check()
passed = all(r["close"] and r["same_ids"] for r in report["checks"])
report["status"] = "parity passed" if passed else "parity failed"
checkpoint()
assert passed, "Parity failed. Download diagnostics in cell 6. Keep the tolerances unchanged."
print("PASS", len(report["checks"]), "comparisons", list(engines))""")

    add("""# 5. Benchmark both cache modes. Timing comes from InferGrain's synchronized greedy loop.
assert report["status"] == "parity passed", "Run cell 4 successfully first."
meta.update(warmup=2, repeats=5, prompt_len=16, generation_len_requested=16,
            notes="perf_counter, IDs 0..15, EOS off, FP32, RSS shared by loaded models, p95=max of five")
report["status"] = "benchmark running"
variants = [(name,c) for name in engines for c in (False,True)]
rows = {v: [] for v in variants}
expected = None
for trial in range(7):
    offset = trial % len(variants)
    for name,cached in variants[offset:] + variants[:offset]:
        engine = engines[name]
        engine.use_kv_cache = cached
        resident = allocated = reserved = None
        if name=="cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
        result = engine.generate_ids(list(range(16)), 16, stop_on_eos=False)
        if name=="cuda":
            torch.cuda.synchronize()
            allocated = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
        if expected is None:
            expected = result.token_ids
        if result.token_ids != expected or len(expected)!=16:
            report.update(status="timed IDs differ", failed_trial=[trial,name,cached,expected,result.token_ids])
            checkpoint()
            raise ValueError("Timed IDs differ. Run cell 6 for diagnostics.")
        if trial>=2:
            s = result.stats
            rows[name,cached].append(dict(trial=trial-2, prefill_ms=s.prefill_ms, ttft_ms=s.ttft_ms,
                decode_ms=s.decode_ms, total_ms=s.total_ms, decode_tps=s.decode_tokens_per_second,
                total_tps=16000/s.total_ms, resident_allocated_bytes=resident,
                peak_allocated_bytes=allocated, peak_reserved_bytes=reserved,
                cpu_rss=psutil.Process().memory_info().rss))
    print("Trial",trial+1,"of 7 complete")
summaries = []
for (name,cached), samples in rows.items():
    summary = dict(meta, backend="InferGrain", device=name, cache=cached, generation_len_actual=len(expected))
    for metric in samples[0]:
        if metric=="trial":
            continue
        values = [s[metric] for s in samples if s[metric] is not None]
        summary["median_"+metric] = median(values) if values else None
        summary["p95_"+metric] = max(values) if values else None
    summaries.append(summary)
    report["cases"].append(dict(summary=summary, samples=samples, ids=expected))
    print(name, "cache",cached,"median decode tok/s",round(summary["median_decode_tps"],2),
          "median total ms",round(summary["median_total_ms"],2),"max allocated bytes",summary["p95_peak_allocated_bytes"])
with (out/"summary.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(summaries[0]))
    writer.writeheader()
    writer.writerows(summaries)
report["status"] = "PASS Linux + CUDA" if gpu else "CPU only - CUDA unverified"
checkpoint()
print(report["status"])""")

    add("""# 6. Download results before disconnecting. No model weights or source are included.
from google.colab import files
checkpoint()
bundle = shutil.make_archive(str(root/"InferGrain-results"), "zip", out)
print(report["status"], bundle)
files.download(bundle)""")
    add(
        """## Reading the report
A full run has 12 parity checks and four benchmark rows. CPU-only runs have six
checks and two rows. Decode rate counts the 15 outputs after the first. Total
time covers all 16 outputs. Memory is in bytes. GPU allocated and reserved
memory are PyTorch counters, not all driver memory. Five trials give only a
rough estimate of tail latency. Keep results private until reviewed.""",
        markdown=True,
    )
    if wheel:
        cells[2]["source"].extend("""
from importlib.metadata import distribution
dist = distribution("infergrain")
assert Path(infergrain.__file__).resolve() == dist.locate_file("infergrain/__init__.py").resolve()
origin = json.loads(dist.read_text("direct_url.json"))
assert origin["archive_info"]["hashes"]["sha256"] == meta["wheel_sha256"]
meta["version"] = dist.version
assert subprocess.check_output(["infergrain", "--version"], text=True).strip() == "infergrain " + dist.version
checkpoint()
""".splitlines(True))
        cells[3]["source"].extend("""
report["status"] = "checking CLI"
checkpoint()
cmd = ["infergrain", "generate", "--model", str(weights), "--prompt", "Artificial intelligence is", "--json"]
cli = json.loads(subprocess.check_output(cmd, text=True))
report["cli"] = cli
checkpoint()
assert cli["device"].startswith("cuda") and cli["cache"]
assert cli["token_ids"] == [257,649,2214,286,2267,326,468,587,287,262,2499,329,257,981,783,13]
print("CLI passed", cli["device"], cli["text"])
""".splitlines(True))
        cells[6]["source"] = [
            line.replace("InferGrain-results", "InferGrain-Wheel-results")
            for line in cells[6]["source"]
        ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return notebook


def write_notebook(notebook: dict, name: str) -> None:
    path = ROOT / "notebooks" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    # Normalize dictionary literals and imports in generated cells only.
    for rules in ("C408,I001", "F401,F811"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                str(path),
                "--select",
                rules,
                "--fix",
                "--unsafe-fixes",
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="embed a local InferGrain wheel for GPU checks")
    wheel = parser.parse_args().wheel
    write_notebook(build(wheel), "InferGrain_Wheel.ipynb" if wheel else "InferGrain_Colab.ipynb")
