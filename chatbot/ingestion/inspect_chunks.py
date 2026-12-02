"""Print chunk statistics and headings for one source file (or all RBI files).

Usage: python ingestion/inspect_chunks.py [substring-of-source-file]   e.g.  Business_Conduct_Directions
"""
import json
import sys
from pathlib import Path

CHUNKS = Path(__file__).resolve().parents[1] / "dataset" / "chunks.jsonl"
needle = sys.argv[1] if len(sys.argv) > 1 else ""

chunks = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]
rbi = [c for c in chunks if c["lender"] == "RBI"]

for f in sorted({c["source_file"] for c in rbi}):
    xs = [c for c in rbi if c["source_file"] == f]
    w = [c["word_count"] for c in xs]
    print(f"{f.split('/')[-1][:58]:58} {len(xs):3} chunks | words min/avg/max {min(w)}/{sum(w) // len(w)}/{max(w)}")

if needle:
    print()
    for c in chunks:
        if needle in c["source_file"]:
            print(f"p{c['page']:>2} {c['word_count']:>3}w | {c['heading'][:170]}")
