from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ragassist.config import get_settings, save_settings_full


def main() -> int:
    s = get_settings()
    if not (s.llm_gguf_path and s.llm_gguf_path.exists()):
        print("LLM GGUF not configured. Set it in Streamlit first.")
        return 2

    py = str(Path(sys.executable))
    bench = str(Path(__file__).resolve().parent / "bench_one_gpu_layer.py")

    candidates = [0, 10, 20, 30, 35, 40, 50, 60]

    best_layers = None
    best_tps = -1.0

    print("Tuning n_gpu_layers via subprocess (more stable on Windows)…")
    for layers in candidates:
        try:
            p = subprocess.run(
                [py, bench, "--layers", str(layers)],
                capture_output=True,
                text=True,
                timeout=180,
            )
            out = (p.stdout or "").strip()
            err = (p.stderr or "").strip()

            if p.returncode != 0:
                msg = err.splitlines()[-1] if err else out
                print(f"layers={layers:>2} FAILED (code {p.returncode}): {msg}")
                continue

            # stdout format: OK layers=X total=Y tps=Z
            print(out)
            parts = out.split()
            tps_part = next((x for x in parts if x.startswith("tps=")), "tps=0")
            tps = float(tps_part.split("=", 1)[1])
            if tps > best_tps:
                best_tps = tps
                best_layers = layers
        except subprocess.TimeoutExpired:
            print(f"layers={layers:>2} FAILED: timeout")
        except Exception as e:
            print(f"layers={layers:>2} FAILED: {type(e).__name__}: {e}")

    if best_layers is None:
        print("No working GPU layer setting found.")
        return 1

    save_settings_full(
        app_dir=s.app_dir,
        llm_gguf_path=str(s.llm_gguf_path),
        embed_model_path=str(s.embed_model_path),
        llm_max_tokens=s.llm_max_tokens,
        llm_n_ctx=s.llm_n_ctx,
        llm_n_threads=s.llm_n_threads,
        llm_n_gpu_layers=int(best_layers),
    )

    print("---")
    print(f"Best n_gpu_layers = {best_layers} (tps ~{best_tps:.1f})")
    print(f"Saved into: {s.app_dir / 'settings.json'}")
    print("Restart Streamlit to apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
