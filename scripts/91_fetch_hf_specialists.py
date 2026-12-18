"""Fetch only the pinned checkpoint files needed for the CPU comparison.

Weights remain under .tools/, which is ignored by Git. Downloads are streamed
to a temporary file and verified against the Hub file size before replacement.
"""

import argparse
import hashlib
from pathlib import Path
from urllib.parse import quote

import requests


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".tools/hf_specialists"
MODELS = {
    "smartbert": {
        "repo": "FrancoMorales1/SmartBERTv2-Vulnerability-Detection",
        "revision": "7c6826e1d3a2e55fa05b47c2323913ccc7b8093d",
        "files": ("best_model.onnx", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"),
    },
    "trustchain": {
        "repo": "emekaphilians/trustchainai-codebert",
        "revision": "4b8fccb9d3f6ad981091b3e88b25c25866bebeb0",
        "files": ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"),
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    entry = MODELS[args.model]
    target_root = BASE / args.model
    with requests.Session() as session:
        metadata = session.get(
            f"https://huggingface.co/api/models/{entry['repo']}/revision/{entry['revision']}?blobs=true",
            timeout=20,
        )
        metadata.raise_for_status()
        sizes = {item["rfilename"]: item["size"] for item in metadata.json()["siblings"]}
        for name in entry["files"]:
            target = target_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == sizes[name]:
                print(f"{name}: cached ({sizes[name]} bytes)", flush=True)
                continue
            url = f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{quote(name)}"
            temp = target.with_name(target.name + ".part")
            digest = hashlib.sha256()
            count = 0
            with session.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with temp.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            digest.update(chunk)
                            count += len(chunk)
            if count != sizes[name]:
                temp.unlink(missing_ok=True)
                raise RuntimeError(f"Size mismatch for {name}: {count} != {sizes[name]}")
            temp.replace(target)
            print(f"{name}: {count} bytes, sha256={digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
