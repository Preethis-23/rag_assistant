from time import time
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from ragassist.config import get_settings
from ragassist.ingest import chunk_text
from ragassist.index import LocalIndex
from sentence_transformers import SentenceTransformer
from ragassist.llm import LlmConfig, LocalLlm
from ragassist.learning import LocalLearner
from ragassist.rag import RagEngine

import traceback
try:
    s = get_settings()
except Exception as e:
    traceback.print_exc()
    raise
embedder = SentenceTransformer(s.embed_model_path)
# sample resume-like text
text = '''John A. Smith\nSoftware Engineer\nEmail: john.smith@example.com\nPhone: +1 (555) 123-4567\nExperience: 5 years at Acme Corp.\nEducation: B.Sc. Computer Science\nSkills: Python, ML, NLP\nSummary: Experienced engineer.'''
chunks = chunk_text(doc_id='d1', source_path='resume.txt', page_hint=None, text=text, chunk_chars=s.chunk_chars, chunk_overlap_chars=s.chunk_overlap_chars)
# warm up embedder (avoid first-query latency)
embedder.encode(["warmup"], normalize_embeddings=False, show_progress_bar=False)
index = LocalIndex.build(chunks=chunks, embedder=embedder, show_progress_bar=False)
llm = None
print('Chunk text repr:', repr(chunks[0].text))
print('Chunk text first line:', chunks[0].text.splitlines()[0])

try:
    if s.llm_gguf_path and s.llm_gguf_path.exists():
        llm = LocalLlm(LlmConfig(model_path=s.llm_gguf_path))
except Exception as e:
    print('LLM not loaded:', e)
learner = LocalLearner(s.app_dir / 'learning.json')
engine = RagEngine(embedder=embedder, index=index, llm=llm, learner=learner)

queries = ['What is the applicant name?', 'What is the applicant email?', 'Summarize the document']
for q in queries:
    t0 = time()
    t_search0 = time()
    retrieved = engine.index.search(query=q, embedder=engine.embedder, top_k=12, alpha=engine.learner.weights.alpha)
    t_search1 = time()
    fast_extract0 = time()
    fe = engine._fast_extract(question=q, sources=[r.chunk for r in retrieved])
    fast_extract1 = time()
    if fe is not None:
        ans = fe
        t1 = time()
        print('Q:', q)
        print('Search time:', t_search1 - t_search0)
        print('Fast extract time:', fast_extract1 - fast_extract0)
        print('Answer repr:', repr(ans.text))
        print('Answer:', ans.text)
        print('Total time:', t1 - t0)
        print('---')
        continue

    ans = engine.answer(question=q)
    t1 = time()
    print('Q:', q)
    print('Search time:', t_search1 - t_search0)
    print('Fast extract time:', fast_extract1 - fast_extract0)
    print('Answer:', ans.text)
    print('Total time:', (t1-t0))
    print('---')
