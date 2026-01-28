from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from huggingface_hub import hf_hub_download, snapshot_download

from ragassist.config import get_settings, save_settings


def main() -> int:
    ap = argparse.ArgumentParser(description="Download local models for Rag Assist (one-time provisioning)")
    ap.add_argument(
        "--embed-repo",
        default="BAAI/bge-small-en-v1.5",
        help="Hugging Face repo for embedding model (default: BAAI/bge-small-en-v1.5)",
    )
    ap.add_argument(
        "--embed-dir",
        default="",
        help="Local folder to store embedding model (default: .ragassist/models/<repo_name>)",
    )
    ap.add_argument(
        "--llm-repo",
        default="",
        help="Optional: Hugging Face repo that contains a GGUF file",
    )
    ap.add_argument(
        "--llm-file",
        default="",
        help="Optional: GGUF filename inside --llm-repo (e.g., model.Q4_K_M.gguf)",
    )
    ap.add_argument(
        "--llm-dir",
        default="",
        help="Optional: Local folder to store GGUF (default: .ragassist/models/llm)",
    )
    args = ap.parse_args()

    s = get_settings()
    models_dir = s.app_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    repo_name = args.embed_repo.split("/")[-1]
    embed_dir = Path(args.embed_dir).expanduser().resolve() if args.embed_dir else (models_dir / repo_name)
    embed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading embedding model: {args.embed_repo} -> {embed_dir}")
    snapshot_download(
        repo_id=args.embed_repo,
        local_dir=str(embed_dir),
        local_dir_use_symlinks=False,
    )

    llm_path = ""
    if args.llm_repo and args.llm_file:
        llm_dir = Path(args.llm_dir).expanduser().resolve() if args.llm_dir else (models_dir / "llm")
        llm_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading GGUF: {args.llm_repo}:{args.llm_file} -> {llm_dir}")
        llm_path = hf_hub_download(
            repo_id=args.llm_repo,
            filename=args.llm_file,
            local_dir=str(llm_dir),
            local_dir_use_symlinks=False,
        )
        print(f"Saved GGUF to: {llm_path}")

    save_settings(
        app_dir=s.app_dir,
        llm_gguf_path=llm_path or "",
        embed_model_path=str(embed_dir),
    )
    print(f"Saved settings to: {s.app_dir / 'settings.json'}")
    if not llm_path:
        print("Note: GGUF not downloaded. Set it in the app sidebar or pass --llm-repo/--llm-file.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
