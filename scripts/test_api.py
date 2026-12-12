from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from api.main import app


def main() -> None:
    print("Running FastAPI backend integration tests...")
    with TestClient(app) as client:
        # 1. Health check
        r = client.get("/api/v1/health")
        assert r.status_code == 200, f"Health failed: {r.text}"
        health = r.json()
        print(f"1. GET /api/v1/health -> status={health['status']}, chunks={health['indexed_chunks']}, alpha={health['hybrid_alpha']}")
        assert health["embed_model_ok"] is True

        # 2. List documents
        r = client.get("/api/v1/documents")
        assert r.status_code == 200
        docs_before = r.json()
        print(f"2. GET /api/v1/documents -> total_documents={docs_before['total_documents']}, total_chunks={docs_before['total_chunks']}")

        # 3. Incremental ingest
        sample_content = (
            "Alice Johnson\n"
            "Staff Backend Engineer\n"
            "Email: alice.johnson@example.org\n"
            "Skills: Python, FastAPI, ChromaDB, Docker\n"
        ).encode("utf-8")
        r = client.post(
            "/api/v1/documents/ingest",
            files=[("files", ("temp_api_test_doc.txt", sample_content, "text/plain"))],
        )
        assert r.status_code == 200, f"Ingest failed: {r.text}"
        ing = r.json()
        print(f"3. POST /api/v1/documents/ingest -> chunks_added={ing['chunks_added']}, total_chunks={ing['total_chunks']}, duration_ms={ing['duration_ms']}")
        assert ing["chunks_added"] >= 1

        # 4. Synchronous query (fast-path)
        r = client.post("/api/v1/chat/query", json={"question": "What is the candidate email?"})
        assert r.status_code == 200, f"Query failed: {r.text}"
        q_res = r.json()
        print(f"4. POST /api/v1/chat/query -> answer={q_res['answer']!r}, citations={len(q_res['citations'])}")
        assert q_res["answer"]

        # 5. Streaming SSE query
        with client.stream("POST", "/api/v1/chat/stream", json={"question": "What is the candidate email?"}) as resp:
            assert resp.status_code == 200
            events = []
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        event_types = [e["type"] for e in events]
        print(f"5. POST /api/v1/chat/stream -> events={event_types}")
        assert "meta" in event_types and "done" in event_types

        # 6. Feedback (helpful=True then helpful=False to preserve alpha)
        r1 = client.post("/api/v1/feedback", json={"helpful": True})
        assert r1.status_code == 200
        a1 = r1.json()["alpha"]
        r2 = client.post("/api/v1/feedback", json={"helpful": False})
        assert r2.status_code == 200
        a2 = r2.json()["alpha"]
        print(f"6. POST /api/v1/feedback -> alpha +0.02={a1:.2f}, restored={a2:.2f}")

        # 7. Delete temporary document
        r = client.delete("/api/v1/documents/temp_api_test_doc.txt")
        assert r.status_code == 200, f"Delete failed: {r.text}"
        del_res = r.json()
        print(f"7. DELETE /api/v1/documents/temp_api_test_doc.txt -> chunks_deleted={del_res['chunks_deleted']}, total_chunks={del_res['total_chunks']}")
        assert del_res["chunks_deleted"] >= 1

    print("[PASS] All FastAPI backend tests passed!")


if __name__ == "__main__":
    main()
