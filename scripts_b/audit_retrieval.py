"""Small lexical retrieval over versioned project documentation, without embeddings."""

import math
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "docs/strategie_hybride_pour_demo_2026-12-18.md",
    "docs/hf_specialists_comparison_2026-12-18.md",
    "docs/blockbench_hf_external_2026-12-18.md",
    "docs/protocole_annotation_reentrance.md",
    "docs/rapport_final_complet.md",
)
STOP = {"avec", "dans", "pour", "sans", "plus", "nous", "vous", "leur", "cette", "notre",
        "comment", "quoi", "quel", "quelle", "sont", "être", "avoir", "fait", "faire", "les",
        "des", "une", "sur", "par", "the", "and", "that", "from", "this", "what", "does"}


def tokens(text):
    return [word for word in re.findall(r"[\wÀ-ÿ]{3,}", text.casefold()) if word not in STOP]


def chunks():
    items = []
    for relative in DOCUMENTS:
        path = ROOT / relative
        if not path.exists():
            continue
        source_text = path.read_text(encoding="utf-8")
        if path.name == "rapport_final_complet.md" and "# Partie III" in source_text:
            source_text = source_text[source_text.index("# Partie III"):]
        heading = path.stem
        body = []
        for line in source_text.splitlines():
            if line.startswith("#") and body:
                text = "\n".join(body).strip()
                if text:
                    for start in range(0, len(text), 2200):
                        items.append({"source": relative, "heading": heading,
                                      "text": text[start:start + 2200]})
                body = []
            if line.startswith("#"):
                heading = line.lstrip("# ").strip()
            else:
                body.append(line)
        text = "\n".join(body).strip()
        if text:
            for start in range(0, len(text), 2200):
                items.append({"source": relative, "heading": heading,
                              "text": text[start:start + 2200]})
    return items


def retrieve(question, limit=3):
    query = Counter(tokens(question))
    if not query:
        return []
    corpus = chunks()
    docs = [Counter(tokens(item["heading"] + " " + item["text"])) for item in corpus]
    document_frequency = Counter(word for counts in docs for word in counts)
    ranked = []
    for index, counts in enumerate(docs):
        score = sum(min(counts[word], 3) * math.log(1 + len(docs) / (1 + document_frequency[word]))
                    for word in query if word in counts)
        if score:
            ranked.append((score, index))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [corpus[index] for _, index in ranked[:limit]]
