from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
import re
import time

from sentence_transformers import SentenceTransformer

from ragassist.index import LocalIndex
from ragassist.learning import LocalLearner
from ragassist.llm import OllamaLlm
from ragassist.profiler import load_model_profile
from ragassist.config import get_settings
from ragassist.types import Answer, Chunk


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are Rag Assist, a precise offline document assistant.\n"
    "Rules you MUST follow:\n"
    "1. Answer ONLY using information from the SOURCES below.\n"
    "2. Read ALL sources carefully before answering. Information may appear anywhere.\n"
    "3. If asked to list items (projects, certifications, skills, etc.), extract ALL matching items from ALL sources.\n"
    "4. Only say 'Not mentioned in the document.' if you truly cannot find ANY relevant information in ANY source.\n"
    "5. For age questions: if a date of birth is not in the SOURCES, output exactly: 'Age not mentioned'\n"
    "6. Be concise. Do NOT mention file paths, chunk IDs, or source metadata.\n"
    "7. Do NOT fabricate or guess beyond what is stated.\n"
)

NOT_MENTIONED = "Not mentioned in the document."
AGE_NOT_MENTIONED = "Age not mentioned"

# Hybrid retrieval blend: 0.65 semantic + 0.35 BM25 keyword
_HYBRID_ALPHA = 0.65


# ---------------------------------------------------------------------------
# Question classification (fast, regex-based)
# ---------------------------------------------------------------------------

def _classify_question(question: str) -> str:
    q = question.strip().lower()
    if re.search(r"\b(summar(y|ize|ise)|overview|brief)\b", q):
        return "summary"
    if re.search(r"\b(age|aged)\b", q) or re.search(r"\bhow\s+old\b", q):
        return "age"
    # Compare must be checked before table so vertical layout is used
    if re.search(r"\b(compar(e|ing|ison)|differ(ence|ent)|vs|versus|side.?by.?side|both)\b", q):
        return "compare"
    # Table/classify must be checked before skills so it takes priority
    if re.search(r"\b(table|tabular|classify|classification|format|structured|list\s+all|list\s+the)\b", q):
        return "table"
    if re.search(r"\bname\b", q):
        return "name"
    if re.search(r"\b(location|address|city|place|where)\b", q):
        return "place"
    if re.search(r"\b(skills?|technologies|tech\s+stack|tools?|tooling|languages?|programming\s+languages?)\b", q):
        return "skills"
    return "other"


# ---------------------------------------------------------------------------
# Deterministic extractors (no LLM needed — fast path)
# ---------------------------------------------------------------------------

def _compute_age_years(dob: date, today: date | None = None) -> int:
    today = today or date.today()
    years = today.year - dob.year
    if (today.month, today.day) < (dob.month, dob.day):
        years -= 1
    return max(years, 0)


def _try_parse_date(s: str) -> date | None:
    raw = re.sub(r"\s+", " ", s.strip()).replace(".", "/").replace("-", "-")
    fmts = [
        "%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y",
        "%d/%m/%Y", "%m/%d/%Y",
        "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(raw, fmt).date()
        except Exception:
            pass
    return None


def _extract_dob(sources: list[Chunk]) -> date | None:
    dob_patterns = [
        re.compile(r"\b(dob|date\s*of\s*birth|birth\s*date|birthdate)\b\s*[:\-]\s*([^\n\r]+)", re.IGNORECASE),
        re.compile(r"\b(dob|date\s*of\s*birth|birth\s*date|birthdate)\b\s+([^\n\r]+)", re.IGNORECASE),
    ]
    for c in sources:
        for pat in dob_patterns:
            m = pat.search(c.text)
            if not m:
                continue
            tail = m.group(2)
            m2 = re.search(
                r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2}\s+\d{4})",
                tail,
            )
            if m2:
                d = _try_parse_date(m2.group(1))
                if d:
                    return d
    return None


def _extract_name(sources: list[Chunk]) -> str | None:
    patterns = [
        re.compile(r"\bname\b\s*[:\-]\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,4})"),
        re.compile(r"\bcandidate\s+name\b\s*[:\-]\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,4})"),
    ]
    for c in sources:
        for pat in patterns:
            m = pat.search(c.text)
            if m:
                return m.group(1).strip()

    stopwords = {
        "software", "engineer", "developer", "manager", "consultant",
        "analyst", "lead", "sr", "jr", "email", "phone", "experience",
        "education", "skills", "summary",
    }
    non_name_starters = {
        "built", "developed", "created", "designed", "implemented",
        "improved", "led", "managed", "worked", "experienced",
    }
    for c in sources:
        lines = [ln.strip() for ln in c.text.splitlines() if ln.strip()]
        if not lines:
            continue
        first = lines[0]
        parts = [p for p in re.split(r"\s+", first) if p]
        if 1 < len(parts) <= 4 and len(first) <= 60 and all(re.match(r"^[A-Za-z.'\-]+$", p) for p in parts):
            return first
        m2 = re.match(r"^([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3})", first)
        if m2:
            candidate = m2.group(1).strip()
            parts_c = candidate.split()
            if len(parts_c) < 2:
                continue
            if parts_c[0].lower().strip(".,") in non_name_starters:
                continue
            while parts_c and parts_c[-1].lower().strip(".,") in stopwords:
                parts_c.pop()
            candidate = " ".join(parts_c).strip()
            if candidate:
                return candidate
    return None


def _extract_place(sources: list[Chunk]) -> str | None:
    labeled = re.compile(r"\b(location|address)\b\s*[:\-]\s*([^\n\r]+)", re.IGNORECASE)
    for c in sources:
        m = labeled.search(c.text)
        if m:
            place = re.sub(r"\s+", " ", m.group(2)).strip()
            if place:
                return place[:120]
    city_state = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\s*,\s*([A-Z]{2}|[A-Z][a-zA-Z]+)\b")
    for c in sources:
        for ln in c.text.splitlines()[:10]:
            m2 = city_state.search(ln.strip())
            if m2:
                return f"{m2.group(1)}, {m2.group(2)}"[:120]
    return None


def _extract_skills(sources: list[Chunk]) -> list[str]:
    skills: list[str] = []
    seen: set[str] = set()
    skills_line = re.compile(r"\bskills\b\s*[:\-]\s*([^\n\r]+)", re.IGNORECASE)
    for c in sources:
        for m in skills_line.finditer(c.text):
            for p in re.split(r"[,;/\|]", m.group(1)):
                s = re.sub(r"\s+", " ", p).strip()
                s_norm = s.lower()
                if 2 <= len(s) <= 40 and s_norm not in seen:
                    seen.add(s_norm)
                    skills.append(s)
    if not skills:
        for c in sources:
            lines = [ln.rstrip() for ln in c.text.splitlines()]
            for i, ln in enumerate(lines):
                if re.match(r"^\s*skills\s*$", ln.strip(), re.IGNORECASE):
                    for ln2 in lines[i + 1: i + 6]:
                        if not ln2.strip():
                            continue
                        for p in re.split(r"[,;/\|•·\-]", ln2):
                            s = re.sub(r"\s+", " ", p).strip()
                            s_norm = s.lower()
                            if 2 <= len(s) <= 40 and s_norm not in seen:
                                seen.add(s_norm)
                                skills.append(s)
    return skills[:12]


# ---------------------------------------------------------------------------
# Answer normalization
# ---------------------------------------------------------------------------

def _normalize_answer_text(text: str, *, max_lines: int = 12) -> str:
    t = (text or "").strip()
    if not t:
        return t
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    # Only drop lines that are SOLELY a source/citation attribution line with no real content.
    # Do NOT drop lines that happen to contain the word 'source' inline (e.g. 'Based on the sources, the name is John').
    filtered = [
        ln for ln in lines
        if not re.match(
            r"^(source[s]?[:\-]|\[s\d\]|from (the )?source[s]?|according to (the )?source[s]?)",
            ln,
            re.IGNORECASE,
        )
    ]
    # If filtering removed everything, keep the original lines
    if not filtered:
        filtered = lines
    return "\n".join(filtered[:max_lines]).strip()


# ---------------------------------------------------------------------------
# Fast extractive path (no LLM)
# ---------------------------------------------------------------------------

def _fast_extract(*, question: str, sources: list[Chunk]) -> Answer | None:
    q = question.lower()

    # Email
    if any(k in q for k in ["email", "e-mail", "contact email"]):
        email_re = re.compile(r"[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}")
        for c in sources:
            m = email_re.search(c.text)
            if m:
                return Answer(text=m.group(0), citations=[c], used_context_chars=len(m.group(0)), refusal=False, duration_seconds=0.0)

    # Phone
    if any(k in q for k in ["phone", "mobile", "contact number", "phone number"]):
        phone_re = re.compile(r"\+?\d[\d\s\-\(\)]{6,}\d")
        for c in sources:
            m = phone_re.search(c.text)
            if m:
                return Answer(text=m.group(0), citations=[c], used_context_chars=len(m.group(0)), refusal=False, duration_seconds=0.0)

    # Candidate name (only when explicitly asking for the person's name, not a project/username/etc.)
    is_person_name_query = (
        re.search(r"\b(applicant|candidate|person|user)(?:'s)?\s+(?:full\s+)?name\b", q)
        or re.search(r"\bname\s+of\s+the\s+(applicant|candidate|person)\b", q)
        or re.search(r"^(?:what\s+is\s+)?(?:the\s+)?(?:full\s+)?name\s*\??$", q.strip())
    )
    has_non_person_entity = re.search(
        r"\b(username|project|app|application|tool|company|school|college|university|certification|skill)\b",
        q,
    )
    if is_person_name_query and not has_non_person_entity:
        patterns = [
            re.compile(r"\bname\b\s*[:\-]\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,4})"),
            re.compile(r"\bcandidate\s+name\b\s*[:\-]\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,4})"),
        ]
        for c in sources:
            for pat in patterns:
                m = pat.search(c.text)
                if m:
                    name = m.group(1).strip()
                    return Answer(text=name, citations=[c], used_context_chars=min(len(c.text), 2000), refusal=False, duration_seconds=0.0)

        # Fallback: first capitalized line
        for c in sources:
            lines = [ln.strip() for ln in c.text.splitlines() if ln.strip()]
            if not lines:
                continue
            first = lines[0]
            parts = [p for p in re.split(r"\s+", first) if p]
            if 1 < len(parts) <= 4 and len(first) <= 40 and all(re.match(r"^[A-Za-z.'\-]+$", p) for p in parts):
                return Answer(text=first, citations=[c], used_context_chars=min(len(c.text), 2000), refusal=False, duration_seconds=0.0)

    return None


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------

@dataclass
class RagEngine:
    embedder: SentenceTransformer
    index: LocalIndex
    llm: OllamaLlm | None
    learner: LocalLearner

    def _prepare_query(
        self,
        *,
        question: str,
    ) -> Answer | tuple[str, int, list[Chunk], int]:
        """Run retrieval + fast-path extraction; return Answer or (user_prompt, max_tokens, used_sources, used_chars)."""
        s = get_settings()
        active_model = self.llm.cfg.model if self.llm else None
        profile = load_model_profile(s.app_dir, active_model)
        rerank_top_k = profile.rerank_top_k if profile else s.rerank_top_k
        max_context_chars = profile.max_context_chars if profile else s.max_context_chars
        base_max_tokens = profile.llm_max_tokens if profile else s.llm_max_tokens

        # -- Retrieve: more candidates, then re-rank down to rerank_top_k --
        alpha = self.learner.weights.alpha if self.learner else _HYBRID_ALPHA
        retrieved = self.index.search(
            query=question,
            embedder=self.embedder,
            top_k=s.top_k,          # fetch 10 candidates
            alpha=alpha,            # adaptive semantic + BM25 blend
        )

        if not retrieved:
            return Answer(
                text="I don't have any indexed documents yet. Please ingest documents first.",
                citations=[],
                used_context_chars=0,
                refusal=True,
            )

        # Re-rank: keep the top rerank_top_k by hybrid score (already sorted)
        top_results = retrieved[:rerank_top_k]
        sources: list[Chunk] = [r.chunk for r in top_results]

        # For small documents (like resumes with < 10 chunks), use ALL chunks
        # so we don't miss sections like projects or certifications.
        total_chunks = len(self.index.chunks)
        if total_chunks <= 10:
            sources = list(self.index.chunks)

        qtype = _classify_question(question)

        # -- Deterministic fast path for age (needs exact DOB computation) --
        if qtype == "age":
            dob = _extract_dob(sources)
            if dob is None:
                return Answer(text=AGE_NOT_MENTIONED, citations=[], used_context_chars=0, refusal=True, duration_seconds=0.0)
            years = _compute_age_years(dob)
            return Answer(text=f"{years} years", citations=sources[:1], used_context_chars=0, refusal=False, duration_seconds=0.0)

        # -- Fast extractive path (email, phone, candidate name) --
        fast = _fast_extract(question=question, sources=sources)
        if fast is not None:
            return fast

        if self.llm is None:
            return Answer(text="LLM not configured.", citations=[], used_context_chars=0, refusal=True, duration_seconds=0.0)

        # For table/list queries, sort sources by document order
        # so the LLM outputs items in sequential (not relevance) order.
        if qtype in ("table", "compare"):
            sources = sorted(sources, key=lambda c: (c.source_path, c.page_hint or "", c.chunk_index))

        # Detect if sources come from multiple documents
        unique_docs = set(c.source_path for c in sources)
        is_multi_doc = len(unique_docs) > 1

        # -- Build context for LLM --
        context_parts: list[str] = []
        used_sources: list[Chunk] = []
        used = 0
        budget_per_chunk = max_context_chars // max(len(sources), 1)
        for i, c in enumerate(sources, start=1):
            doc_name = Path(c.source_path).stem if c.source_path else ""
            page_info = f" ({c.page_hint})" if c.page_hint else ""
            header = f"[S{i} — {doc_name}{page_info}]" if is_multi_doc else f"[S{i}]"
            body = c.text[: budget_per_chunk]
            part = f"{header}\n{body}\n\n"
            used += len(part)
            context_parts.append(part)
            used_sources.append(c)
            if used >= max_context_chars:
                break

        # -- Style hint per question type --
        if qtype == "name":
            style = "Return the full name only, nothing else."
        elif qtype == "place":
            style = "Return the location/address only, nothing else."
        elif qtype == "skills":
            style = "Return a comma-separated list of the person's skills."
        elif qtype == "compare":
            if is_multi_doc:
                style = (
                    "Create a VERTICAL comparison markdown table. "
                    "The FIRST column must be 'Attribute' (e.g. Name, Email, Education, Skills, Projects, Certifications, etc.). "
                    "Each subsequent column should be one document/resume. "
                    "Use the person's name or filename as the column header. "
                    "Each row compares ONE attribute across all documents. "
                    "Do NOT use a horizontal layout where each row is a full person. "
                    "Include ALL attributes found. If an attribute is missing in one document, write '-'."
                )
            else:
                style = (
                    "Format the answer as a neat vertical markdown table with 'Attribute' and 'Value' columns. "
                    "Each row should be one attribute. Include ALL details found."
                )
        elif qtype == "table":
            if is_multi_doc:
                style = (
                    "Format the answer as a markdown table. "
                    "Since data comes from multiple documents, use a VERTICAL layout: "
                    "first column is 'Attribute', other columns are one per document. "
                    "List rows in document order. Include ALL items found across ALL sources."
                )
            else:
                style = (
                    "Format the answer as a neat markdown table with appropriate column headers. "
                    "List rows in the same order they appear in the SOURCES (do NOT reorder). "
                    "Include ALL items found across ALL sources."
                )
        elif qtype == "summary":
            style = "Write a 2-3 sentence summary followed by bullet-point highlights."
        else:
            style = "Answer in 1-3 sentences using only what is in the SOURCES."

        user_prompt = (
            f"SOURCES:\n{''.join(context_parts)}\n"
            f"QUESTION: {question}\n"
            f"INSTRUCTION: {style}\n"
            f"ANSWER:"
        )

        # -- Determine max tokens based on question type --
        max_tokens = int(base_max_tokens)
        if qtype == "summary":
            max_tokens = max(max_tokens, 400)
        elif qtype in ("table", "compare"):
            max_tokens = max(max_tokens, 800)
        elif qtype == "skills":
            max_tokens = max(min(max_tokens, 200), 120)
        elif qtype in ("name", "place"):
            max_tokens = min(max_tokens, 40)
        else:
            max_tokens = max(min(max_tokens, 256), 80)

        return user_prompt, max_tokens, used_sources, used

    def _extract_usage_stats(self) -> tuple[int | None, int | None, int | None, float | None]:
        usage = getattr(self.llm, "last_usage", None)
        prompt_tokens = int(usage["prompt_tokens"]) if isinstance(usage, dict) and "prompt_tokens" in usage else None
        completion_tokens = int(usage["completion_tokens"]) if isinstance(usage, dict) and "completion_tokens" in usage else None
        total_tokens = int(usage["total_tokens"]) if isinstance(usage, dict) and "total_tokens" in usage else None
        tok_per_sec = usage.get("tok_per_sec") if isinstance(usage, dict) else None
        return prompt_tokens, completion_tokens, total_tokens, tok_per_sec

    def answer(self, *, question: str, chat_history: list[tuple[str, str]] | None = None) -> Answer:
        prepared = self._prepare_query(question=question)
        if isinstance(prepared, Answer):
            return prepared

        user_prompt, max_tokens, used_sources, used = prepared
        assert self.llm is not None

        t0 = time.time()
        text = self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user_prompt,
            max_tokens=max_tokens,
        ).strip()
        duration = time.time() - t0

        prompt_tokens, completion_tokens, total_tokens, tok_per_sec = self._extract_usage_stats()
        text = _normalize_answer_text(text, max_lines=15)

        low = text.lower()
        if any(k in low for k in ["cannot find", "can't find", "not found", "not contained", "not mentioned"]) and len(text) < 60:
            text = NOT_MENTIONED
        refusal = text == NOT_MENTIONED

        return Answer(
            text=text,
            citations=[] if refusal else used_sources,
            used_context_chars=used,
            refusal=refusal,
            duration_seconds=duration,
            llm_prompt_tokens=prompt_tokens,
            llm_completion_tokens=completion_tokens,
            llm_total_tokens=total_tokens,
            llm_tokens_per_second=tok_per_sec,
            ollama_model=self.llm.cfg.model if self.llm else None,
        )

    def stream_answer(self, *, question: str) -> Iterator[dict]:
        """Yield SSE-ready event dicts: 'meta', 'token', and 'done'."""
        prepared = self._prepare_query(question=question)
        if isinstance(prepared, Answer):
            yield {
                "type": "meta",
                "fast_path": True,
                "citations": [
                    {
                        "chunk_id": c.chunk_id,
                        "source": Path(c.source_path).name if c.source_path else "",
                        "page_hint": c.page_hint,
                        "snippet": c.text[:240],
                    }
                    for c in prepared.citations
                ],
            }
            if prepared.text:
                yield {"type": "token", "content": prepared.text}
            yield {
                "type": "done",
                "text": prepared.text,
                "refusal": prepared.refusal,
                "used_context_chars": prepared.used_context_chars,
                "duration_seconds": prepared.duration_seconds or 0.0,
                "tok_per_sec": None,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
            return

        user_prompt, max_tokens, used_sources, used = prepared
        assert self.llm is not None

        yield {
            "type": "meta",
            "fast_path": False,
            "citations": [
                {
                    "chunk_id": c.chunk_id,
                    "source": Path(c.source_path).name if c.source_path else "",
                    "page_hint": c.page_hint,
                    "snippet": c.text[:240],
                }
                for c in used_sources
            ],
        }

        t0 = time.time()
        parts: list[str] = []
        for token in self.llm.stream_generate(
            system=SYSTEM_PROMPT,
            user=user_prompt,
            max_tokens=max_tokens,
        ):
            parts.append(token)
            yield {"type": "token", "content": token}

        duration = time.time() - t0
        full_text = _normalize_answer_text("".join(parts).strip(), max_lines=15)
        low = full_text.lower()
        if any(k in low for k in ["cannot find", "can't find", "not found", "not contained", "not mentioned"]) and len(full_text) < 60:
            full_text = NOT_MENTIONED
        refusal = full_text == NOT_MENTIONED
        prompt_tokens, completion_tokens, _, tok_per_sec = self._extract_usage_stats()

        yield {
            "type": "done",
            "text": full_text,
            "refusal": refusal,
            "used_context_chars": used,
            "duration_seconds": round(duration, 3),
            "tok_per_sec": tok_per_sec,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
