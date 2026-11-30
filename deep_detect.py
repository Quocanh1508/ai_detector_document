"""Deep AI-text check: document score + per-sentence scores using a public HF detector.

Usage: python deep_detect.py <file.txt>   (or pipe text via stdin)
"""
import sys
from pathlib import Path

from transformers import pipeline

sys.path.insert(0, str(Path(__file__).parent / "detection-model-pipeline" / "code"))
from sentence_splitter import split_sentences  # reuse the repo's splitter

MODEL = "Hello-SimpleAI/chatgpt-detector-roberta"  # trained on HC3; English only


def ai_prob(results):
    # Labels are "Human" / "ChatGPT"; return probability of ChatGPT.
    return [next(s["score"] for s in r if s["label"] != "Human") for r in results]


def main():
    text = Path(sys.argv[1]).read_text(encoding="utf-8") if len(sys.argv) > 1 else sys.stdin.read()
    if not text.strip():
        sys.exit("Empty input.")
    clf = pipeline("text-classification", model=MODEL, top_k=None, truncation=True, max_length=512)
    sentences = split_sentences(text)
    doc = ai_prob(clf([text]))[0]
    sent = ai_prob(clf(sentences, batch_size=16)) if sentences else []

    print(f"Document AI probability: {doc:.1%}  (model reads only the first ~512 tokens)")
    flagged = sum(p >= 0.5 for p in sent)
    print(f"Sentences flagged as AI: {flagged}/{len(sent)}\n")
    for i, (s, p) in enumerate(zip(sentences, sent), 1):
        tag = "AI   " if p >= 0.5 else "Human"
        print(f"[{i:>3}] {tag} {p:6.1%}  {s}")
    print("\nAdvisory signal only, not proof of authorship. Short sentences are unreliable.")


if __name__ == "__main__":
    main()
