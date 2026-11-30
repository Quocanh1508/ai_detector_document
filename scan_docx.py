"""Scan a Vietnamese .docx paragraph-by-paragraph for AI-generated text.

Usage: python scan_docx.py <file.docx> [report.md]
"""
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from transformers import pipeline

# Unvalidated community model (PhoBERT-large); LABEL_1 = AI per our own sanity check.
MODEL = "kngann2201/vietnamese-ai-detection-v2"
MIN_WORDS = 25    # shorter lines (headings, captions, table cells) are noise
CHUNK_WORDS = 150  # PhoBERT limit is 256 tokens


def docx_paragraphs(path):
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        # keep only visible text runs (<w:t>), which drops TOC/field codes
        text = "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", p))
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').strip()
        if text:
            yield text


def chunks(words):
    for i in range(0, len(words), CHUNK_WORDS):
        yield " ".join(words[i:i + CHUNK_WORDS])


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "reports" / f"{src.stem}_ai_scan.md"
    chapter, items = "Phần mở đầu", []
    for text in docx_paragraphs(src):
        if re.match(r"^(CHƯƠNG \d+|LỜI MỞ ĐẦU|KẾT LUẬN|TÀI LIỆU THAM KHẢO)", text, re.I) and len(text) < 150:
            chapter = text[:80]
            continue
        words = text.split()
        if len(words) >= MIN_WORDS and "PAGEREF" not in text:
            items += [(chapter, text, c) for c in chunks(words)]

    clf = pipeline("text-classification", model=MODEL, top_k=None, truncation=True, max_length=256)
    scores = [next(s["score"] for s in r if s["label"] == "LABEL_1") for r in clf([c for _, _, c in items], batch_size=16)]

    # aggregate per paragraph (word-weighted over its chunks)
    para = {}
    for (ch, text, c), p in zip(items, scores):
        n = len(c.split())
        e = para.setdefault(text, [ch, 0.0, 0])
        e[1] += p * n
        e[2] += n
    rows = [(ch, t, s / n, n) for t, (ch, s, n) in para.items()]

    by_ch = defaultdict(lambda: [0, 0])
    for ch, _, p, n in rows:
        by_ch[ch][0] += n * (p >= 0.5)
        by_ch[ch][1] += n
    total_ai, total = sum(v[0] for v in by_ch.values()), sum(v[1] for v in by_ch.values())

    lines = [f"# Quét AI: {src.name}", "", f"Mô hình: `{MODEL}` (chưa được kiểm chứng; chỉ là tín hiệu tham khảo).", "",
             f"**Tỷ lệ chữ nằm trong đoạn bị gắn AI (≥50%): {total_ai / total:.1%}** ({total_ai}/{total} từ, {len(rows)} đoạn ≥{MIN_WORDS} từ)", "",
             "| Chương | Từ bị gắn AI | Tổng từ | Tỷ lệ |", "|---|---:|---:|---:|"]
    lines += [f"| {ch} | {a} | {n} | {a / n:.0%} |" for ch, (a, n) in by_ch.items()]
    lines += ["", "## Các đoạn bị gắn AI (cao nhất trước)", ""]
    for ch, t, p, n in sorted(rows, key=lambda r: -r[2]):
        if p >= 0.5:
            lines.append(f"- **{p:.0%}** · {ch} · {n} từ\n  > {t[:400]}{'…' if len(t) > 400 else ''}\n")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:8 + len(by_ch)]))
    print(f"\nĐã lưu báo cáo: {out}")


if __name__ == "__main__":
    main()
