"""Extract text from every PDF in chatbot/dataset/pdfs/ into chatbot/dataset/extracted/ (one .txt per PDF).

Page markers like "=== Page 3 ===" are kept so chunks can cite a page later.
Prints a quality report: chars per page, and files that look suspicious.
"""
import re
import warnings
from pathlib import Path

import pypdfium2 as pdfium

warnings.filterwarnings("ignore", category=UserWarning)

DATASET = Path(__file__).resolve().parents[1] / "dataset"
PDF_ROOT = DATASET / "pdfs"
OUT_ROOT = DATASET / "extracted"


NOISE_LINE = re.compile(
    r"[ऀ-ॿ�]"  # Devanagari / broken-glyph lines (RBI bilingual headers)
    r"|^Withdrawn$"  # RBI watermark on superseded directions; status is recorded in metadata.csv instead
    r"|^Caution: RBI never sends|^offers funds to anyone|^Tel No:|^Department of Regulation, Central Office"
)


def clean_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = "\n".join(l for l in text.split("\n") if not NOISE_LINE.search(l.strip()))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract(pdf_path: Path) -> list[str]:
    doc = pdfium.PdfDocument(str(pdf_path))
    pages = []
    for i in range(len(doc)):
        pages.append(clean_page(doc[i].get_textpage().get_text_bounded()))
    return pages


def quality_flags(pages: list[str]) -> list[str]:
    flags = []
    total = sum(len(p) for p in pages)
    empty = [i + 1 for i, p in enumerate(pages) if len(p) < 50]
    if empty:
        flags.append(f"near-empty pages {empty}")
    if total:
        junk = sum(1 for c in "".join(pages) if c == "�" or (ord(c) < 32 and c not in "\n\t"))
        if junk / total > 0.01:
            flags.append(f"{junk} garbled chars")
    return flags


def main() -> None:
    print(f"{'file':72} {'pages':>5} {'chars':>7}  flags")
    for pdf in sorted(PDF_ROOT.rglob("*.pdf")):
        rel = pdf.relative_to(PDF_ROOT)
        pages = extract(pdf)
        out = OUT_ROOT / rel.with_suffix(".txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n\n".join(f"=== Page {i + 1} ===\n{p}" for i, p in enumerate(pages)), encoding="utf-8")
        flags = quality_flags(pages)
        print(f"{str(rel)[:72]:72} {len(pages):>5} {sum(map(len, pages)):>7}  {'; '.join(flags)}")


if __name__ == "__main__":
    main()
