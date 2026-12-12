"""Quick GPU + speed test for Ollama.

Run:  python scripts/test_gpu_speed.py
"""
import json, time, urllib.request

BASE = "http://localhost:11434"
MODEL = "qwen2.5:3b"


def check_gpu():
    """Check if the model is loaded and what processor it uses."""
    try:
        req = urllib.request.Request(f"{BASE}/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read())
        for m in data.get("models", []):
            name = m.get("name", "")
            size_vram = m.get("size_vram", 0)
            size = m.get("size", 0)
            pct = round(size_vram / size * 100) if size else 0
            print(f"  Model: {name}")
            print(f"  VRAM usage: {size_vram/1e9:.2f} GB / {size/1e9:.2f} GB ({pct}% GPU)")
            return pct
    except Exception as e:
        print(f"  Could not check: {e}")
    return None


def speed_test():
    """Run a short generation and measure wall time."""
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is 2+2? Reply in one word."}],
        "stream": False,
        "options": {"num_predict": 32, "num_ctx": 2048, "temperature": 0.1},
    }).encode()

    req = urllib.request.Request(
        f"{BASE}/api/chat", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    wall = time.monotonic() - t0

    reply = data.get("message", {}).get("content", "")
    eval_count = data.get("eval_count", 0)
    eval_ns = data.get("eval_duration", 1)
    prompt_ns = data.get("prompt_eval_duration", 1)
    tok_s = eval_count / (eval_ns / 1e9) if eval_ns else 0

    print(f"  Reply: {reply.strip()}")
    print(f"  Wall time: {wall:.2f}s")
    print(f"  Prompt eval: {prompt_ns/1e9:.2f}s")
    print(f"  Generation: {eval_ns/1e9:.2f}s  ({tok_s:.1f} tok/s)")
    print(f"  Tokens generated: {eval_count}")
    return wall


if __name__ == "__main__":
    print("\n=== GPU Check ===")
    pct = check_gpu()
    if pct is None:
        print("  Model not loaded yet — will load on first request.\n")

    print("\n=== Speed Test (first call may be slow due to model loading) ===")
    wall1 = speed_test()

    print("\n=== Speed Test (second call — model already in VRAM) ===")
    wall2 = speed_test()

    print("\n=== GPU Check (after load) ===")
    check_gpu()

    print(f"\n{'='*40}")
    if wall2 and wall2 < 6:
        print(f"✅ PASS — second call took {wall2:.2f}s (< 6s target)")
    else:
        print(f"❌ FAIL — second call took {wall2:.2f}s (> 6s target)")
