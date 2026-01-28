from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from sentence_transformers import SentenceTransformer

from ragassist.config import get_settings
from ragassist.ingest import ingest_paths
from ragassist.index import LocalIndex


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Rag Assist local index")
    ap.add_argument("paths", nargs="+", help="Files to ingest (pdf/docx/txt)")
    args = ap.parse_args()

    s = get_settings()
    embedder = SentenceTransformer(s.embed_model_path)

    chunks = ingest_paths(
        [Path(p) for p in args.paths],
        chunk_chars=s.chunk_chars,
        chunk_overlap_chars=s.chunk_overlap_chars,
    )
    index = LocalIndex.build(chunks=chunks, embedder=embedder, show_progress_bar=True)

    out_dir = s.app_dir / "index"
    index.save(out_dir)
    print(f"Saved index to: {out_dir}")
    print(f"Chunks: {len(chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
