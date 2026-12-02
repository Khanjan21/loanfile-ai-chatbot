"""Chunk extracted text files into chatbot/dataset/chunks.jsonl.

Three methods, chosen by doc_type from metadata.csv:
  topic   — regulation, mitc, kfs, terms, agreement, policy
            Split at headings / numbered clauses; each section = one chunk.
  table   — any doc that contains fee/interest tables
            Whole table kept as one chunk; also topic-chunks the non-table parts.
  sliding — guide, fee_page, overview
            500-token window, 100-token overlap.

Every chunk carries: chunk_id, heading, text, method,
lender, lender_type, doc_type, status, page, source_file, source_url, collected_date.
"""

import csv
import hashlib
import json
import re
from pathlib import Path

DATASET   = Path(__file__).resolve().parents[1] / "dataset"
EXT_ROOT  = DATASET / "extracted"
OUT_FILE  = DATASET / "chunks.jsonl"

WINDOW      = 500   # tokens (words) for sliding window
OVERLAP     = 100
MAX_WORDS   = 800   # topic chunks over this get sub-split

TOPIC_TYPES   = {"regulation", "mitc", "kfs", "terms", "agreement", "policy"}
SLIDING_TYPES = {"guide", "fee_page"}

# TOC lines: "Some heading ....... 7"  or  "1.2 .............. 14"
TOC_RE = re.compile(r"\.{4,}\s*\d+\s*$")

# ── heading detection ──────────────────────────────────────────────────────────
HEAD_RE = re.compile(
    r"^("
    r"(?:\d+[\.\)]\s)"            # 1. or 1)
    r"|(?:\d+\(\w+\)\s)"          # 5(i)
    r"|(?:[A-Z][A-Z\s\-/]{4,}$)"  # ALL CAPS LINE  (at least 5 chars)
    r"|(?:Chapter\s+\d)"          # Chapter 3
    r"|(?:Part\s+[A-Z0-9])"       # Part A
    r"|(?:Section\s+\d)"          # Section 2
    r"|(?:Schedule\s+[IVX\d])"    # Schedule I
    r"|(?:Annex)"                  # Annex
    r"|(?:#+\s)"                   # ## markdown style
    r")"
)

TABLE_ROW_RE = re.compile(
    r"(\|)|"                       # pipe-delimited
    r"((?:\s{2,}\S+){3,})|"        # 3+ space-separated columns
    r"([₹%]\s*\d)|"                # ₹ or % followed by digit
    r"(\d[\d,]+\s+(?:p\.?a\.?|per annum|%|lakh|crore))"  # rate / amount
)

# ── helpers ───────────────────────────────────────────────────────────────────

def uid(text: str, n: int) -> str:
    h = hashlib.md5(text.encode()).hexdigest()[:6]
    return f"{n:05d}_{h}"


def words(text: str) -> list[str]:
    return text.split()


def is_heading(line: str) -> bool:
    return bool(HEAD_RE.match(line.strip()))


def is_table_row(line: str) -> bool:
    return bool(TABLE_ROW_RE.search(line))


def is_toc_line(line: str) -> bool:
    """Table-of-contents entry — dots leading to a page number. Skip as content."""
    return bool(TOC_RE.search(line.strip()))


def is_fee_table(text: str) -> bool:
    """True only if the table block contains at least one ₹ or % — a real fee/rate table."""
    return bool(re.search(r"[₹%]", text))


def sub_split(heading: str, text: str, page: int, method: str) -> list[dict]:
    """Break a chunk that is over MAX_WORDS into ~MAX_WORDS pieces, keeping the heading as prefix."""
    wds = text.split()
    if len(wds) <= MAX_WORDS:
        return [{"heading": heading, "text": text, "method": method, "page": page}]
    out, part = [], 0
    while part * MAX_WORDS < len(wds):
        slice_words = wds[part * MAX_WORDS: (part + 1) * MAX_WORDS]
        label = f"{heading} (part {part + 1})" if part > 0 else heading
        out.append({"heading": label, "text": " ".join(slice_words),
                    "method": method, "page": page})
        part += 1
    return out


def parse_pages(txt: str) -> list[tuple[int, str]]:
    """Return [(page_no, page_text), ...]."""
    parts = re.split(r"=== Page (\d+) ===", txt)
    out = []
    for i in range(1, len(parts), 2):
        out.append((int(parts[i]), parts[i + 1].strip()))
    return out


# ── table detector ────────────────────────────────────────────────────────────

def extract_tables(lines: list[str]) -> list[tuple[int, int]]:
    """Return [(start, end)] line index spans of table blocks (>=3 consecutive table rows)."""
    spans, start = [], None
    for i, line in enumerate(lines):
        if is_table_row(line):
            if start is None:
                start = i
        else:
            if start is not None and (i - start) >= 3:
                spans.append((start, i))
            start = None
    if start is not None and (len(lines) - start) >= 3:
        spans.append((start, len(lines)))
    return spans


def heading_above(lines: list[str], table_start: int) -> str:
    """Find the nearest non-empty line above the table that looks like a label."""
    for i in range(table_start - 1, max(table_start - 6, -1), -1):
        line = lines[i].strip()
        if line and len(line) < 120:
            return line
    return "Table"


# ── Method 1 & 2: topic + table chunking ─────────────────────────────────────

def topic_and_table_chunks(pages: list[tuple[int, str]]) -> list[dict]:
    """Split by headings; pull out full tables as separate chunks."""
    chunks = []

    # flatten to (page, line) pairs
    flat: list[tuple[int, str]] = []
    for pno, ptext in pages:
        for line in ptext.split("\n"):
            flat.append((pno, line))

    lines = [l for _, l in flat]
    pnos  = [p for p, _ in flat]

    table_spans = extract_tables(lines)
    table_set   = set()
    for s, e in table_spans:
        table_set.update(range(s, e))

    # --- emit table chunks first (whole table = 1 chunk, only if fee/rate table) ---
    for s, e in table_spans:
        heading = heading_above(lines, s)
        text    = "\n".join(lines[s:e]).strip()
        if len(text) < 30:
            continue
        if not is_fee_table(text):   # skip city lists, TOC rows, etc.
            continue
        chunks.append({"heading": heading, "text": text,
                        "method": "table", "page": pnos[s]})

    # --- topic chunks from non-table lines ---
    cur_heading = "Introduction"
    cur_lines: list[str] = []
    cur_page = pnos[0] if pnos else 1

    def flush():
        text = "\n".join(cur_lines).strip()
        if len(text) > 60:
            chunks.append({"heading": cur_heading, "text": text,
                            "method": "topic", "page": cur_page})

    for i, (pno, line) in enumerate(flat):
        if i in table_set:
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if is_toc_line(stripped):    # skip table-of-contents entries
            continue
        if is_heading(stripped):
            flush()
            cur_heading = stripped.lstrip("#").strip()
            cur_lines   = []
            cur_page    = pno
        else:
            cur_lines.append(stripped)

    flush()

    # sub-split any topic chunk that is still too large
    final = []
    for c in chunks:
        if c["method"] == "topic":
            final.extend(sub_split(c["heading"], c["text"], c["page"], "topic"))
        else:
            final.append(c)
    return final


# ── Regulation chunking (RBI directions) ─────────────────────────────────────
# RBI directions are hierarchical: Chapter > Section (A.) > Sub-section (A.1) > numbered paragraph (9.).
# Paragraph numbers sometimes have no space after the dot ("20.In the matter..."), so the generic
# HEAD_RE misses them and whole sections merge. This chunker tracks the hierarchy explicitly and
# puts it into each chunk's heading, e.g. "NBFC Responsible Business Conduct Directions > Chapter III
# > B. Key Facts Statement > paras 29-31".

REG_LABELS = {  # file stem -> short label used as the first part of every heading
    "RBI_NBFC_Responsible_Business_Conduct_Directions": "NBFC Responsible Business Conduct Directions",
    "RBI_NBFC_Responsible_Business_Conduct_Annex1_KFS_Format": "NBFC Directions Annex I - Key Facts Statement format",
    "RBI_Digital_Lending_Directions_2025": "Digital Lending Directions 2025",
    "RBI_Prepayment_Charges_on_Loans_Directions_2025": "Pre-payment Charges on Loans Directions 2025",
}
REG_PACK  = 350   # max words when packing consecutive paragraphs into one chunk
REG_SPLIT = 350   # a single paragraph/section longer than this is split at sub-item boundaries; keeps each
                  # chunk about one rule so its embedding stays focused (a 600-word chunk blurs the key sentence)

CHAPTER_RE   = re.compile(r"^(Chapter\s+[IVXLC]+\s*[:–—\-]|Annex(?:ure)?\s+[IVX\d]+\s*[:–—\-])")
SECTION_RE   = re.compile(r"^([A-Z])\.\s+\S")           # "A. Short Title"
SUBSEC_RE    = re.compile(r"^([A-Z]\.\d+)\s+\S")        # "A.2 Loan appraisal"
PARA_RE      = re.compile(r"^(\d{1,3})\.(?!\d)\s*\S")   # "9. text", "20.text", "3.(i) text"; not "2.5%"
TOC_TITLE_RE = re.compile(r"^\d{1,3}\.\s*[A-Z].*\.{4,}\s*\d+\s*$")
SUBITEM_RE   = re.compile(r"^(\([a-z0-9]+\)|[ivxlc]+[\.\)]|[a-z]\))\s")  # "(i)", "iv.", "a)"
DELETED_RE   = re.compile(r"^\d{1,3}\.\s*\[Deleted\]")


def split_unit(lines: list[str]) -> list[list[str]]:
    """Split an over-long unit into pieces <= REG_SPLIT words, breaking only before sub-items like (i), a)."""
    blocks: list[list[str]] = [[]]
    for ln in lines:
        if SUBITEM_RE.match(ln) and blocks[-1]:
            blocks.append([])
        blocks[-1].append(ln)
    pieces: list[list[str]] = [[]]
    for b in blocks:
        if pieces[-1] and sum(len(x.split()) for x in pieces[-1]) + sum(len(x.split()) for x in b) > REG_SPLIT:
            pieces.append([])
        pieces[-1].extend(b)
    return pieces


def regulation_chunks(pages: list[tuple[int, str]], label: str) -> list[dict]:
    raw = [(p, l.strip()) for p, t in pages for l in t.split("\n")]
    titled = sum(1 for _, l in raw if TOC_TITLE_RE.match(l)) >= 5   # numbered paras are short section titles
    flat = [(p, l) for p, l in raw if l and not re.fullmatch(r"\d{1,3}", l) and not is_toc_line(l)]
    merged: list[tuple[int, str]] = []   # re-join section titles wrapped over two lines ("... Repayment /" + "Cancellation ...")
    for p, l in flat:
        if merged and (SECTION_RE.match(merged[-1][1]) or SUBSEC_RE.match(merged[-1][1])) \
                and re.search(r"(/|\b(?:in the|of|and|for|to|on|by))$", merged[-1][1]) and not PARA_RE.match(l):
            merged[-1] = (merged[-1][0], merged[-1][1] + " " + l)
        else:
            merged.append((p, l))
    flat = merged
    first = next((i for i, (_, l) in enumerate(flat) if CHAPTER_RE.match(l)), None)
    if first is not None:        # drop title page + table of contents
        flat = flat[first:]

    chunks: list[dict] = []
    ctx = {"chapter": "", "section": "", "subsec": ""}
    units: list[dict] = []       # each: {"no", "page", "lines"}
    last_no = [0]

    def emit(heading: str, lines: list[str], page: int) -> None:
        text = "\n".join(lines).strip()
        if len(text) >= 60:
            chunks.append({"heading": heading, "text": text, "method": "topic", "page": page})

    def flush() -> None:
        units_ = [u for u in units if not (u["lines"] and DELETED_RE.match(u["lines"][0]))]
        units.clear()
        if not units_:
            return
        base = " > ".join(x for x in (label, ctx["chapter"], ctx["section"], ctx["subsec"]) if x)
        if titled:               # each numbered section is its own chunk, split if too long
            for u in units_:
                title = (u["lines"][0][:90] if u["no"] else "")
                for i, piece in enumerate(split_unit(u["lines"])):
                    h = " > ".join(x for x in (base, title) if x) + (f" (part {i + 1})" if i else "")
                    emit(h, piece, u["page"])
            return
        cur: list[dict] = []
        def emit_pack() -> None:
            if not cur:
                return
            nos = [u["no"] for u in cur if u["no"]]
            span = f" > paras {nos[0]}-{nos[-1]}" if len(nos) > 1 and nos[0] != nos[-1] else (f" > para {nos[0]}" if nos else "")
            emit(base + span, [ln for u in cur for ln in u["lines"]], cur[0]["page"])
            cur.clear()
        for u in units_:
            words_u = sum(len(x.split()) for x in u["lines"])
            if words_u > REG_SPLIT:          # long paragraph: its own chunk(s)
                emit_pack()
                for i, piece in enumerate(split_unit(u["lines"])):
                    para = f" > para {u['no']}" if u["no"] else ""
                    emit(f"{base}{para}" + (f" (part {i + 1})" if i else ""), piece, u["page"])
                continue
            if cur and sum(len(x.split()) for v in cur for x in v["lines"]) + words_u > REG_PACK:
                emit_pack()
            cur.append(u)
        emit_pack()

    for page, line in flat:
        if CHAPTER_RE.match(line):
            flush(); ctx.update(chapter=line[:100], section="", subsec=""); continue
        if SUBSEC_RE.match(line) and len(line) < 110:
            flush(); ctx["subsec"] = line; continue
        if SECTION_RE.match(line) and len(line) < 110:
            flush(); ctx.update(section=line, subsec=""); continue
        m = PARA_RE.match(line)
        if m and (last_no[0] == 0 or int(m.group(1)) in (last_no[0] + 1, last_no[0] + 2) or int(m.group(1)) == 1):
            if titled:
                flush()
            last_no[0] = int(m.group(1))
            units.append({"no": last_no[0], "page": page, "lines": [line]})
            continue
        if not units:
            units.append({"no": None, "page": page, "lines": []})
        units[-1]["lines"].append(line)
    flush()
    return chunks


# ── Method 3: sliding window ──────────────────────────────────────────────────

def sliding_chunks(pages: list[tuple[int, str]]) -> list[dict]:
    chunks = []
    # flatten all words, track page per word
    all_words: list[str] = []
    word_pages: list[int] = []
    for pno, ptext in pages:
        for w in ptext.split():
            all_words.append(w)
            word_pages.append(pno)

    total = len(all_words)
    step  = WINDOW - OVERLAP
    pos   = 0
    seq   = 0
    while pos < total:
        end   = min(pos + WINDOW, total)
        chunk = " ".join(all_words[pos:end])
        chunks.append({"heading": f"Passage {seq + 1}",
                        "text": chunk, "method": "sliding",
                        "page": word_pages[pos]})
        pos += step
        seq += 1
    return chunks


# ── Method 3b: heading-aware sliding window for scraped web pages ─────────────
# scrape_to_pdf.py saves each page's real sections as dataset/scraped_pages/<same path>.json. Using them, a chunk
# is headed by the page's own section title (e.g. "Prepayment charges") instead of "Passage 7". Sections are packed
# together up to WINDOW words; a single section longer than WINDOW is slid with OVERLAP, as before.

SIDECAR_ROOT = DATASET / "scraped_pages"


def load_sidecar(rel_pdf: str) -> dict | None:
    path = SIDECAR_ROOT / Path(rel_pdf).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def find_page(pages: list[tuple[int, str]], snippet: str) -> int:
    """Page of the PDF whose text contains the start of `snippet` (whitespace-insensitive); 1 if not found."""
    norm = lambda s: re.sub(r"\s+", " ", s).lower()
    needle = norm(snippet)[:40]
    for pno, ptext in pages:
        if needle and needle in norm(ptext):
            return pno
    return 1


def section_chunks(sections: list[dict], pages: list[tuple[int, str]]) -> list[dict]:
    chunks: list[dict] = []
    buf: list[dict] = []
    buf_words = 0

    def flush() -> None:
        nonlocal buf, buf_words
        if buf:
            if len(buf) == 1:
                heading, text = buf[0]["heading"], buf[0]["text"]
            else:
                heading = f"{buf[0]['heading']} — {buf[-1]['heading']}"
                text = "\n\n".join(f"{s['heading']}\n{s['text']}" for s in buf)
            chunks.append({"heading": heading, "text": text, "method": "sliding",
                           "page": find_page(pages, buf[0]["text"])})
        buf, buf_words = [], 0

    for s in sections:
        w = len(s["text"].split())
        if w > WINDOW:
            flush()
            wds = s["text"].split()
            for k, pos in enumerate(range(0, len(wds), WINDOW - OVERLAP)):
                piece = " ".join(wds[pos:pos + WINDOW])
                chunks.append({"heading": s["heading"] + (f" (part {k + 1})" if k else ""), "text": piece,
                               "method": "sliding", "page": find_page(pages, piece)})
                if pos + WINDOW >= len(wds):
                    break
            continue
        if buf_words + w > WINDOW:
            flush()
        buf.append(s)
        buf_words += w
    flush()
    return chunks


# ── main ──────────────────────────────────────────────────────────────────────

def load_metadata() -> dict[str, dict]:
    meta = {}
    with (DATASET / "metadata.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta[row["file"]] = row
    return meta


def main() -> None:
    meta    = load_metadata()
    counter = 0
    stats: dict[str, int] = {}

    with OUT_FILE.open("w", encoding="utf-8") as out:
        for txt_path in sorted(EXT_ROOT.rglob("*.txt")):
            rel_txt = txt_path.relative_to(EXT_ROOT)
            rel_pdf = str(rel_txt.with_suffix(".pdf")).replace("\\", "/")

            if rel_pdf not in meta:
                print(f"SKIP  {rel_pdf} (no metadata row)")
                continue

            m     = meta[rel_pdf]
            dtype = m["doc_type"]
            pages = parse_pages(txt_path.read_text(encoding="utf-8"))

            # choose method
            if dtype == "regulation":
                raw = regulation_chunks(pages, REG_LABELS.get(txt_path.stem, txt_path.stem))
            elif dtype in TOPIC_TYPES:
                raw = topic_and_table_chunks(pages)
            elif dtype in SLIDING_TYPES:
                # still pull tables out first, slide over the rest
                table_raw   = topic_and_table_chunks(pages)
                table_only  = [c for c in table_raw if c["method"] == "table"]
                sidecar     = load_sidecar(rel_pdf)
                if sidecar:   # scraped page with known section headings
                    raw = table_only + section_chunks(sidecar["sections"], pages)
                else:         # no headings available: plain sliding window
                    raw = table_only + sliding_chunks(pages)
            else:
                raw = sliding_chunks(pages)

            file_count = 0
            for c in raw:
                if not c["text"].strip():
                    continue
                chunk = {
                    "chunk_id"      : uid(c["text"], counter),
                    "heading"       : c["heading"],
                    "text"          : c["text"],
                    "method"        : c["method"],
                    "lender"        : m["lender"],
                    "lender_type"   : m["lender_type"],
                    "doc_type"      : dtype,
                    "status"        : m["status"],
                    "page"          : c["page"],
                    "source_file"   : rel_pdf,
                    "source_url"    : m["source_url"],
                    "collected_date": m["collected_date"],
                    "word_count"    : len(c["text"].split()),
                }
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                counter      += 1
                file_count   += 1

            stats[rel_pdf] = file_count
            print(f"OK  {rel_pdf[:70]:70} → {file_count:3} chunks")

    # ── summary ──
    print(f"\n{'─'*60}")
    print(f"Total chunks : {counter}")
    print(f"Total files  : {len(stats)}")
    sizes = list(stats.values())
    print(f"Avg per file : {sum(sizes)/len(sizes):.1f}")
    print(f"Output       : {OUT_FILE}")

    # flag suspiciously small or large chunks
    import json as _json
    tiny, huge = [], []
    for line in OUT_FILE.read_text(encoding="utf-8").splitlines():
        c = _json.loads(line)
        if c["word_count"] < 20:
            tiny.append(c["chunk_id"])
        elif c["word_count"] > 1200:
            huge.append(c["chunk_id"])
    if tiny:
        print(f"\n⚠  {len(tiny)} tiny chunks (<20 words): {tiny[:5]}")
    if huge:
        print(f"⚠  {len(huge)} huge chunks (>1200 words): {huge[:5]}")
    print("Done.")


if __name__ == "__main__":
    main()
