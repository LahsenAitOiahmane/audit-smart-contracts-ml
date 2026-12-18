"""CPU evaluation of two published Solidity classifiers on pinned RSD sources.

Runs one checkpoint per process to limit peak memory. Checkpoints live under
.tools/hf_specialists and Solidity sources are streamed, not stored.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts_b.solidity_functions import extract_functions  # noqa: E402

spec = importlib.util.spec_from_file_location("nvidia_pilot", ROOT / "scripts/88_nvidia_llm_pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
MODELS_DIR = ROOT / ".tools/hf_specialists"
OUT = ROOT / "experiments/hf_specialists_v1"
PROCESS = psutil.Process()


def prep_function(code):
    import jsbeautifier
    code = pilot.uncomment(code)
    options = jsbeautifier.default_options()
    options.indent_size = 4
    code = jsbeautifier.beautify(code, options)
    return " ".join(line.rstrip() for line in code.splitlines() if line.strip()).replace("\t", " ")


def smartbert():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    path = MODELS_DIR / "smartbert"
    tokenizer = Tokenizer.from_file(str(path / "tokenizer/tokenizer.json"))
    tokenizer.enable_truncation(max_length=510)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path / "best_model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {item.name for item in session.get_inputs()}
    assert {"input_ids", "attention_mask"}.issubset(inputs), inputs

    def predict(source):
        functions = extract_functions(source.encode("utf-8"))
        probabilities = []
        for function in functions:
            encoded = tokenizer.encode(prep_function(function.code))
            values = {
                "input_ids": np.asarray([encoded.ids], dtype=np.int64),
                "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
            }
            logits = session.run(None, values)[0][0]
            exp = np.exp(logits - max(logits))
            p = exp / exp.sum()
            probabilities.append((float(p[0]), int(np.argmax(p)), function.name))
        if not probabilities:
            return 0.0, 0, "", "no_named_function"
        best = max(probabilities)
        decision = int(any(label == 0 for _, label, _ in probabilities))
        return best[0], decision, best[2], "ok"

    return predict


def trustchain():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    path = MODELS_DIR / "trustchain"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
    id2label = {int(key): value for key, value in model.config.id2label.items()}

    def predict(source):
        inputs = tokenizer(pilot.uncomment(source), truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=0)
        label = int(torch.argmax(probs))
        return float(probs[1]), int(id2label[label] == "reentrancy"), id2label[label], "ok"

    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("smartbert", "trustchain"))
    parser.add_argument("--suite", choices=("development", "holdout", "all"), default="development")
    parser.add_argument("--max-cases", type=int, default=16)
    args = parser.parse_args()
    cases = list(pilot.all_rsd_cases() if args.suite == "all" else pilot.case_names(
        pilot.HOLDOUT_FAMILIES if args.suite == "holdout" else pilot.FAMILIES))[:args.max_cases]
    predict = smartbert() if args.model == "smartbert" else trustchain()
    rows = []
    output = OUT / f"{args.model}_{args.suite}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    for name, truth, family in cases:
        raw, source = pilot.fetch_source(name)
        start = time.monotonic()
        score, decision, focus, status = predict(source)
        latency = time.monotonic() - start
        rss_mb = PROCESS.memory_info().rss / 1e6
        if rss_mb > 4500:
            raise MemoryError(f"Process exceeded 4.5 GB: {rss_mb:.1f} MB")
        rows.append({
            "case": name, "family": family, "truth": truth,
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "model": args.model, "score_reentrancy": round(score, 9),
            "decision": decision, "predicted_focus": focus, "status": status,
            "latency_s": round(latency, 3), "rss_mb": round(rss_mb, 1),
        })
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {decision} score={score:.3f} rss={rss_mb:.0f}MB", flush=True)
    print(f"Saved {len(rows)} predictions to {output}")


if __name__ == "__main__":
    main()
