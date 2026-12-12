from time import time
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from ragassist.config import get_settings
from ragassist.index import LocalIndex
from sentence_transformers import SentenceTransformer
from ragassist.llm import OllamaConfig, OllamaLlm
from ragassist.learning import LocalLearner
from ragassist.rag import RagEngine

def run_evaluation():
    print("Initializing RAG Engine for Accuracy Evaluation...")
    s = get_settings()
    
    # Load embedding model and index
    embedder = SentenceTransformer(s.embed_model_path)
    index_dir = s.app_dir / "index"
    if not index_dir.exists():
        print(f"ERROR: No index found at {index_dir}. Please upload documents first.")
        return
        
    # Ensure index exists or rebuild it from local uploads
    try:
        index = LocalIndex.load(index_dir)
    except Exception as e:
        print("ChromaDB index not initialized. Rebuilding from uploads...")
        from ragassist.ingest import ingest_paths
        uploads_dir = s.app_dir / "uploads"
        if not uploads_dir.exists() or not list(uploads_dir.glob("*")):
            print("ERROR: No upload files found to rebuild index.")
            return
        files = list(uploads_dir.glob("*"))
        print(f"Re-indexing {len(files)} uploaded files...")
        chunks = ingest_paths(files, chunk_chars=s.chunk_chars, chunk_overlap_chars=s.chunk_overlap_chars)
        index = LocalIndex.build(chunks=chunks, embedder=embedder, show_progress_bar=False)
        index.save(index_dir)
        print("ChromaDB index successfully built and saved.")

    llm = OllamaLlm(OllamaConfig(base_url=s.ollama_base_url, model=s.ollama_model))
    learner = LocalLearner(s.app_dir / 'learning.json')
    engine = RagEngine(embedder=embedder, index=index, llm=llm, learner=learner)
    
    # Test cases mapping questions to expected substrings in the answers
    test_suite = [
        # Deterministic / Fast-path fields
        ("What is the applicant's name?", ["Preethiswaran", "Preethis"]),
        ("What is the candidate email?", ["preethiswarang@gmail.com", "preethisff@gmail.com"]),
        ("What is the candidate phone number?", ["8838288992"]),
        ("Where does the applicant live?", ["Coimbatore", "Tamil Nadu", "Salem"]),
        
        # Extractive LLM fields
        ("What degree is the candidate pursuing?", ["B.Tech", "Artificial Intelligence", "Data Science"]),
        ("Which college did the applicant attend?", ["Sri Shakthi Institute", "Sri Shakthi"]),
        ("What was the candidate's CGPA?", ["8.2", "8.10"]),
        ("Name the voice cloning project built by the candidate.", ["Voice Cloning", "Echo Voice Replica"]),
        ("What tech stack was used in Echo Voice Replica?", ["PyTorch", "Tacotron", "HiFi-GAN", "Librosa"]),
        ("What is the scam detection app name?", ["PrivGuard"]),
        ("What tech stack was used in PrivGuard?", ["Flask", "Android", "SQLite", "Scikit-learn"]),
        ("How many LeetCode questions has the candidate solved?", ["280"]),
        ("What certification did the candidate get from Infosys Springboard?", ["TensorFlow"]),
        ("What certification did the candidate get from GUVI?", ["Python"]),
        ("What certification did the candidate get from Simplilearn?", ["Machine Learning", "SQL Database"]),
        ("List the programming languages candidate knows.", ["Python", "C", "C++", "Java", "SQL"]),
        ("What is the candidate's LeetCode username?", ["preethis_23"]),
        ("What school did the candidate complete 12th standard at?", ["PSG"]),
        ("What was the 12th standard percentage?", ["86.83%"]),
        ("Name the candidate's voice assistant project.", ["Voice Assistant"]),
    ]
    
    total = len(test_suite)
    passed = 0
    total_latency = 0.0
    
    print(f"\nRunning {total} evaluation test cases...\n" + "-"*50)
    
    for i, (q, expected_keywords) in enumerate(test_suite, start=1):
        t0 = time()
        ans = engine.answer(question=q)
        dt = time() - t0
        total_latency += dt
        
        # Check if any expected keyword is present in the answer
        success = any(kw.lower() in ans.text.lower() for kw in expected_keywords)
        if success:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"
            
        print(f"Test {i}/{total}: {status} ({dt:.2f}s)")
        print(f"  Q: {q}")
        print(f"  A: {repr(ans.text)}")
        print(f"  Expected one of: {expected_keywords}")
        print("-"*50)
        
    accuracy = (passed / total) * 100
    avg_latency = total_latency / total
    
    print("\n=== EVALUATION REPORT ===")
    print(f"Total Test Cases: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Overall Accuracy: {accuracy:.1f}%")
    print(f"Average Latency: {avg_latency:.2f}s per query")
    print("=========================")
    
    # Save results to a file for reproducibility
    (s.app_dir / "eval_results.txt").write_text(
        f"Evaluation Results\n"
        f"Total: {total}\n"
        f"Passed: {passed}\n"
        f"Accuracy: {accuracy:.1f}%\n"
        f"Avg Latency: {avg_latency:.2f}s\n",
        encoding="utf-8"
    )

if __name__ == "__main__":
    run_evaluation()
