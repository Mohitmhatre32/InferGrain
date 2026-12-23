"""Generate the Phase 4D GPU notebook using the Phase 4C setup and pinned snapshot."""

import hashlib

from build_colab import ROOT, build, write_notebook


def main() -> None:
    notebook = build()
    cells = notebook["cells"]

    def replace(i, text):
        cells[i]["source"] = text.strip().splitlines(True)

    replace(
        0,
        """# InferGrain · Phase 4D GPU comparison
**Use a fresh hosted GPU runtime.** Run the six numbered code cells in order.
Cell 3 downloads about 551 MB of public GPT-2 files. The notebook contains your
project source. Keep it private. No Drive mount, login token or GitHub upload needed.

**60 configurations · 300 measured trials.** Cell 5 saves after each prompt/output
pair. Rerun cell 5 to resume in the same live session. Run cell 6 to download
partial or final results before disconnecting. A runtime reset discards local files.""",
    )
    replace(
        1,
        "".join(cells[1]["source"])
        + """
assert gpu, "Select a hosted GPU and restart from cell 1."
meta.update(device="cuda", warmup=2, repeats=5, attention="eager",
    notes="FP32, batch 1, IDs range(prompt length), EOS off, perf_counter. Both models resident. p95=max of five.")
report.update(workloads={}, phase="4D")
checkpoint()""",
    )
    replace(
        3,
        "".join(cells[3]["source"]).split("engines = {}")[0]
        + """
from transformers import GPT2LMHeadModel

report["load_ms"] = {}
start = perf_counter()
engine = InferenceEngine.from_pretrained(weights, device="cuda")
torch.cuda.synchronize()
report["load_ms"]["InferGrain_with_tokenizer"] = (perf_counter()-start)*1000
start = perf_counter()
hf = GPT2LMHeadModel.from_pretrained(weights, local_files_only=True,
    use_safetensors=True, attn_implementation="eager").float().to(engine.device).eval()
torch.cuda.synchronize()
report["load_ms"]["HF_model_only"] = (perf_counter()-start)*1000
models = {"InferGrain": engine.model, "HF": hf}
assert hf.device == engine.device and hf.device.type == "cuda"
assert all(not m.training and all(p.dtype == torch.float32 for p in m.parameters()) for m in models.values())
print("Both models ready on", engine.device, meta["gpu"])
checkpoint()""",
    )
    runner = (ROOT / "benchmarks/gpu_matrix.py").read_text(encoding="utf-8")
    digest = hashlib.sha256(runner.encode()).hexdigest()
    replace(
        4,
        "# 4. Define the matched benchmark and run three short numerical checks.\n"
        + runner
        + f'\nmeta["runner_sha256"] = "{digest}"\n'
        + """
report["modes"] = MODES
report["checks"] = []
for prompt in ("The capital of France is", "2 + 2 =", "Hello, world!"):
    check = parity(models,engine.tokenizer.encode(prompt,add_special_tokens=False),8)
    report["checks"].append({"prompt":prompt, **check})
    print(prompt, "max error",check["max_abs"], "close",check["close"], "same IDs",check["same_ids"])
    checkpoint()
print("Ready for the full matrix. Differences are flagged for review.")""",
    )
    replace(
        5,
        """# 5. Keep the session open. Rerun just this cell after an interruption.
assert len(report["checks"]) == 3, "Complete cell 4 first"
run_matrix(models,report,out)
for case in report["cases"]:
    s = case["summary"]
    print(s["prompt_len"], s["generation_len_actual"], s["backend"], "cache",s["cache"],
          round(s["median_decode_tps"],2),"decode tok/s",
          round(s["median_total_ms"],1),"ms total")""",
    )
    replace(6, "".join(cells[6]["source"]).replace("InferGrain-results", "InferGrain-4D-results"))
    replace(
        7,
        """## Reading your results
**PASS** means all workload checks agreed within the supplied tolerances and greedy IDs matched.
**REVIEW parity** means timing finished but at least one comparison differed. Send the ZIP
in either case. First differing positions and uncached top-two scores are recorded when IDs differ.
Compare equal cache settings and lengths. Decode excludes the first output. GPU peaks
include both models. Extra peak is the increase above allocated memory before the trial.
Five-sample p95 is the maximum observation. No training or model upload occurs.""",
    )
    write_notebook(notebook, "InferGrain_4D_GPU.ipynb")


if __name__ == "__main__":
    main()
