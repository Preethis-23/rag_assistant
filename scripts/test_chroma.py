from time import time
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from ragassist.config import get_settings
from ragassist.ingest import chunk_text
from ragassist.index import LocalIndex
from sentence_transformers import SentenceTransformer

def main():
    print("Testing ChromaDB integration...")
    s = get_settings()
    
    print("Loading embedding model...")
    embedder = SentenceTransformer(s.embed_model_path)
    
    # Sample document
    text = """
    Jane Doe is a Backend Engineer.
    Email: jane.doe@example.com
    Phone: +1 (555) 987-6543
    Experience: 4 years at Google.
    Skills: Go, Python, PostgreSQL, Docker.
    """
    
    chunks = chunk_text(
        doc_id='test_doc_1', 
        source_path='test_resume.txt', 
        page_hint=None, 
        text=text, 
        chunk_chars=s.chunk_chars, 
        chunk_overlap_chars=s.chunk_overlap_chars
    )
    
    print(f"Parsed {len(chunks)} chunks.")
    
    print("Building LocalIndex with ChromaDB...")
    t0 = time()
    index = LocalIndex.build(chunks=chunks, embedder=embedder, show_progress_bar=False)
    t_build = time() - t0
    print(f"Built index in {t_build:.3f}s")
    
    test_dir = s.app_dir / "test_chroma_index"
    print(f"Saving index to {test_dir}...")
    index.save(test_dir)
    
    print("Loading index back...")
    loaded_index = LocalIndex.load(test_dir)
    print(f"Successfully loaded index. Total chunks in database: {len(loaded_index.chunks)}")
    
    # Query test
    query = "What is the candidate email?"
    print(f"Running search query: '{query}'")
    t1 = time()
    results = loaded_index.search(query=query, embedder=embedder, top_k=2, alpha=0.65)
    t_search = time() - t1
    print(f"Search query finished in {t_search*1000:.3f} ms")
    
    print("Results:")
    for i, res in enumerate(results, start=1):
        print(f"  {i}. score={res.score:.4f} [vec={res.vec_score:.4f}, bm25={res.bm25_score:.4f}] text: {repr(res.chunk.text[:80])}")
        
    assert len(results) > 0, "No search results returned"
    assert "jane.doe@example.com" in results[0].chunk.text, "Correct chunk not retrieved"
    print("[PASS] ChromaDB Integration Test Passed Successfully!")
    
    # Clean up test index folder
    import shutil
    try:
        shutil.rmtree(test_dir)
    except Exception:
        pass

if __name__ == "__main__":
    main()
