from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import re
import time

from sentence_transformers import SentenceTransformer

from ragassist.index import LocalIndex
from ragassist.learning import LocalLearner
from ragassist.llm import LocalLlm
from ragassist.config import get_settings
from ragassist.types import Answer, Chunk


SYSTEM_PROMPT = (
    "You are Rag Assist, an offline enterprise assistant. "
    "You must answer STRICTLY from the provided SOURCES. "
    "If the answer is not explicitly contained in the SOURCES, you MUST output exactly: 'Not mentioned in the document.' "
    "For age questions, if a date of birth is not explicitly in the SOURCES, output exactly: 'Age not mentioned'. "
    "Be concise and do not include file paths or internal metadata in your final answer."
)


NOT_MENTIONED = "Not mentioned in the document."
AGE_NOT_MENTIONED = "Age not mentioned"


def _classify_question(question: str) -> str:
    q = question.strip().lower()

    # Use word-boundary regex to avoid substring bugs (e.g., "age" in "language").
    if re.search(r"\b(summar(y|ize|ise)|summary)\b", q):
        return "summary"
    if re.search(r"\b(age|aged)\b", q) or re.search(r"\bhow\s+old\b", q):
        return "age"
    if re.search(r"\b(name)\b", q):
        return "name"
    if re.search(r"\b(location|address|city|place|where)\b", q):
        return "place"
    if re.search(r"\b(skills?|technologies|tech\s+stack|tools?|tooling|languages?|programming\s+languages?)\b", q):
        return "skills"
    return "other"


def _compute_age_years(dob: date, today: date | None = None) -> int:
    today = today or date.today()
    years = today.year - dob.year
    if (today.month, today.day) < (dob.month, dob.day):
        years -= 1
    return max(years, 0)


def _normalize_answer_text(text: str, *, max_lines: int = 10) -> str:
    t = (text or "").strip()
    if not t:
        return t
    
    # Remove filler/meta lines (user asked to avoid citations/paths/sources in output).
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    lines = [
        ln
        for ln in lines
        if not re.search(r"\b(source|sources|provided\s+in\s+the\s+source)\b", ln, re.IGNORECASE)
    ]
    
    if not lines:
        return ""
        
    # Join logically
    out = "\n".join(lines[:max_lines]).strip()
    return out


def _try_parse_date(s: str) -> date | None:
    raw = s.strip()
    raw = re.sub(r"\s+", " ", raw)
    raw = raw.replace(".", "/").replace("-", "-")

    # Common formats seen in resumes.
    fmts = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%m-%d-%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d %Y",
        "%B %d %Y",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(raw, fmt).date()
        except Exception:
            pass
    return None


def _extract_dob(sources: list[Chunk]) -> date | None:
    # Look for explicit DOB / Date of Birth.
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
            # Extract a date-looking substring.
            m2 = re.search(r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2}\s+\d{4})", tail)
            if not m2:
                continue
            d = _try_parse_date(m2.group(1))
            if d:
                return d
    return None


def _extract_name(sources: list[Chunk]) -> str | None:
    patterns = [
        re.compile(r"\bname\b\s*[:\-]\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,4})"),
        re.compile(r"\bcandidate\s+name\b\s*[:\-]\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,4})"),
    ]
    for c in sources:
        for pat in patterns:
            m = pat.search(c.text)
            if m:
                return m.group(1).strip()

    # Fallback: first line / leading capitalized group.
    stopwords = {
        "software",
        "engineer",
        "developer",
        "manager",
        "consultant",
        "analyst",
        "lead",
        "sr",
        "jr",
        "email",
        "phone",
        "experience",
        "education",
        "skills",
        "summary",
    }
    for c in sources:
        lines = [ln.strip() for ln in c.text.splitlines() if ln.strip()]
        if not lines:
            continue
        first = lines[0]

        parts = [p for p in re.split(r"\s+", first) if p]
        if 1 < len(parts) <= 4 and len(first) <= 60 and all(re.match(r"^[A-Za-z.'-]+$", p) for p in parts):
            return first

        m2 = re.match(r"^([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})", first)
        if m2:
            candidate = m2.group(1).strip()
            parts_c = candidate.split()
            while parts_c and parts_c[-1].lower().strip(".,") in stopwords:
                parts_c.pop()
            candidate = " ".join(parts_c).strip()
            if candidate:
                return candidate
    return None


def _extract_place(sources: list[Chunk]) -> str | None:
    # Prefer explicit labels.
    labeled = re.compile(r"\b(location|address)\b\s*[:\-]\s*([^\n\r]+)", re.IGNORECASE)
    for c in sources:
        m = labeled.search(c.text)
        if m:
            place = re.sub(r"\s+", " ", m.group(2)).strip()
            if place:
                return place[:120]

    # Common: City, ST / City, State.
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

    # Skills: A, B, C
    skills_line = re.compile(r"\bskills\b\s*[:\-]\s*([^\n\r]+)", re.IGNORECASE)
    for c in sources:
        for m in skills_line.finditer(c.text):
            tail = m.group(1)
            parts = re.split(r"[,;/\|]", tail)
            for p in parts:
                s = re.sub(r"\s+", " ", p).strip()
                s_norm = s.lower()
                if len(s) < 2 or len(s) > 40:
                    continue
                if s_norm in seen:
                    continue
                seen.add(s_norm)
                skills.append(s)

    # If no labeled line, try to locate a Skills section header and parse next lines.
    if not skills:
        for c in sources:
            lines = [ln.rstrip() for ln in c.text.splitlines()]
            for i, ln in enumerate(lines):
                if re.match(r"^\s*skills\s*$", ln.strip(), re.IGNORECASE):
                    for ln2 in lines[i + 1 : i + 6]:
                        if not ln2.strip():
                            continue
                        parts = re.split(r"[,;/\|•·\-]", ln2)
                        for p in parts:
                            s = re.sub(r"\s+", " ", p).strip()
                            s_norm = s.lower()
                            if len(s) < 2 or len(s) > 40:
                                continue
                            if s_norm in seen:
                                continue
                            seen.add(s_norm)
                            skills.append(s)

    return skills[:12]


@dataclass
class RagEngine:
    embedder: SentenceTransformer
    index: LocalIndex
    llm: LocalLlm | None
    learner: LocalLearner

    def _fast_extract(self, *, question: str, sources: list[Chunk]) -> Answer | None:
        """Fast, heuristic-based extractors for common factoid QA (name, email, phone) and short info."""
        q = question.lower()

        # Email
        if any(k in q for k in ["email", "e-mail", "contact email"]):
            email_re = re.compile(r"[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}")
            for c in sources:
                m = email_re.search(c.text)
                if m:
                    return Answer(text=m.group(0), citations=[], used_context_chars=len(m.group(0)), refusal=False, duration_seconds=0.0)

        # Phone
        if any(k in q for k in ["phone", "mobile", "contact number", "phone number"]):
            phone_re = re.compile(r"\+?\d[\d\s\-\(\)]{6,}\d")
            for c in sources:
                m = phone_re.search(c.text)
                if m:
                    return Answer(text=m.group(0), citations=[], used_context_chars=len(m.group(0)), refusal=False, duration_seconds=0.0)

        # Name (resume-ish)
        if any(k in q for k in ["applicant", "candidate", "resume", "cv"]) and "name" in q:
            # 1) Try explicit patterns.
            patterns = [
                re.compile(r"\bname\b\s*[:\-]\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,4})"),
                re.compile(r"\bcandidate\s+name\b\s*[:\-]\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,4})"),
            ]
            for c in sources:
                for pat in patterns:
                    m = pat.search(c.text)
                    if m:
                        name = m.group(1).strip()
                        return Answer(text=f"{name}", citations=[], used_context_chars=min(len(c.text), 2000), refusal=False, duration_seconds=0.0)

            # 2) Fallback: first line that looks like a name.
            for c in sources:
                lines = [ln.strip() for ln in c.text.splitlines() if ln.strip()]
                if not lines:
                    continue
                first = lines[0]
                parts = [p for p in re.split(r"\s+", first) if p]
                if 1 < len(parts) <= 4 and len(first) <= 40 and all(re.match(r"^[A-Za-z.'-]+$", p) for p in parts):
                    return Answer(text=f"{first}", citations=[], used_context_chars=min(len(c.text), 2000), refusal=False, duration_seconds=0.0)
                # Fallback: take leading capitalized word groups from the long first line
                m2 = re.match(r"^([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})", first)
                if m2:
                    candidate = m2.group(1).strip()
                    # Trim trailing tokens that look like role/title words
                    stopwords = {"software", "engineer", "developer", "manager", "consultant", "analyst", "lead", "sr", "jr", "email", "phone", "experience", "education", "skills", "summary"}
                    parts_c = candidate.split()
                    while parts_c and parts_c[-1].lower().strip(".,") in stopwords:
                        parts_c.pop()
                    candidate = " ".join(parts_c)
                    return Answer(text=f"{candidate}", citations=[], used_context_chars=min(len(c.text), 2000), refusal=False, duration_seconds=0.0)

        # Short extractive answer: look for sentences that contain query keywords
        tokens = [t for t in re.findall(r"\w+", q) if len(t) > 2]
        if tokens:
            for c in sources:
                sents = re.split(r"(?<=[.!?])\s+", c.text)
                for sent in sents:
                    low = sent.lower()
                    if all(tok in low for tok in tokens[:3]):
                        # Return first matching sentence (trimmed to 2 lines max)
                        out = " ".join(low.strip().split())
                        if len(out) > 240:
                            out = out[:237].rstrip() + "..."
                        return Answer(text=out.capitalize(), citations=[], used_context_chars=len(out), refusal=False, duration_seconds=0.0)

        return None

    def answer(self, *, question: str, chat_history: list[tuple[str, str]] | None = None) -> Answer:
        # Prefer semantic retrieval (embeddings) over BM25 keyword matching.
        alpha = 1.0
        qtype = _classify_question(question)

        retrieved = self.index.search(query=question, embedder=self.embedder, top_k=12, alpha=alpha)
        # Use a few chunks for better coverage
        retrieved = retrieved[:6]

        sources: list[Chunk] = [r.chunk for r in retrieved]

        if not sources:
            return Answer(
                text="I don't have any indexed documents yet. Please ingest documents first.",
                citations=[],
                used_context_chars=0,
                refusal=True,
            )

        # Fast path: for common factoid questions we can answer directly from sources
        # without invoking the LLM (significantly reduces latency).
        fast = self._fast_extract(question=question, sources=sources)
        if fast is not None:
            return fast

        # Only special-case age: it requires a deterministic computation from explicit DOB.
        # All other questions are answered by the LLM using retrieved text.
        if qtype == "age":
            dob = _extract_dob(sources)
            if dob is None:
                return Answer(text=AGE_NOT_MENTIONED, citations=[], used_context_chars=0, refusal=True, duration_seconds=0.0)
            # Deterministic age calc (derived from explicit DOB).
            years = _compute_age_years(dob)
            return Answer(text=f"{years} years", citations=[], used_context_chars=0, refusal=False, duration_seconds=0.0)

        # Deterministic extractors for common resume-style questions.
        if qtype == "name":
            name = _extract_name(sources)
            if name:
                return Answer(text=name, citations=[], used_context_chars=0, refusal=False, duration_seconds=0.0)

        if qtype == "place":
            place = _extract_place(sources)
            if place:
                return Answer(text=place, citations=[], used_context_chars=0, refusal=False, duration_seconds=0.0)

        if qtype == "skills":
            skills = _extract_skills(sources)
            if skills:
                return Answer(text=", ".join(skills), citations=[], used_context_chars=0, refusal=False, duration_seconds=0.0)

        if self.llm is None:
            return Answer(text="LLM not configured.", citations=[], used_context_chars=0, refusal=True, duration_seconds=0.0)

        context_parts: list[str] = []
        used = 0
        # Increased limits for better accuracy, relying on GPU if available for speed
        max_body_chars = 1600
        max_total_context_chars = 4500

        for i, c in enumerate(sources, start=1):
            # Avoid leaking full file paths into the prompt; keep minimal source hints.
            header = f"[S{i}] ({c.page_hint or 'n/a'})"
            body = c.text[:max_body_chars]
            part = f"{header}\n{body}\n\n"
            used += len(part)
            context_parts.append(part)
            if used >= max_total_context_chars:
                break

        # Keep latency predictable: omit chat history from the prompt for now.
        history_txt = ""

        wants_summary = qtype == "summary"
        # Keep prompts minimal for speed; rely on SYSTEM_PROMPT for strict policy.
        if qtype == "name":
            style = "Return the name only."
        elif qtype == "place":
            style = "Return the place/location only."
        elif qtype == "skills":
            style = "Return skills as a comma-separated list."
        elif wants_summary:
            style = "Write 2 lines: 'Summary:' and 'Highlights:'."
        else:
            style = "Answer concisely."

        user_prompt = (
            f"SOURCES:\n{''.join(context_parts)}\n"
            f"QUESTION: {question}\n"
            f"STYLE: {style}\n"
        )

        # Allow more tokens for the answer.
        # wants_summary might need more.
        s = get_settings()
        # Respect user-configured cap. Summaries tend to need more, but keep within the cap.
        max_tokens = min(int(s.llm_max_tokens), 512)
        if wants_summary:
            max_tokens = max(max_tokens, 200)
        else:
            max_tokens = max(max_tokens, 80)
        
        t0 = time.time()
        text = self.llm.generate(system=SYSTEM_PROMPT, user=user_prompt, max_tokens=max_tokens).strip()
        t1 = time.time()
        duration = t1 - t0

        usage = getattr(self.llm, "last_usage", None)
        prompt_tokens = int(usage.get("prompt_tokens")) if isinstance(usage, dict) and "prompt_tokens" in usage else None
        completion_tokens = int(usage.get("completion_tokens")) if isinstance(usage, dict) and "completion_tokens" in usage else None
        total_tokens = int(usage.get("total_tokens")) if isinstance(usage, dict) and "total_tokens" in usage else None
        tok_per_sec = (float(completion_tokens) / duration) if (completion_tokens is not None and duration > 0) else None

        gpu_layers = None
        gpu_offload_supported = None
        try:
            gpu_layers = int(getattr(self.llm, "cfg").n_gpu_layers)
        except Exception:
            gpu_layers = None
        try:
            gpu_offload_supported = getattr(self.llm, "gpu_offload_supported", None)
        except Exception:
            gpu_offload_supported = None

        text = _normalize_answer_text(text, max_lines=15)

        # Force exact fallback phrase for consistency.
        low = text.lower()
        if any(k in low for k in ["cannot find", "can't find", "not found", "not contained", "not mentioned"]) and len(text) < 50:
             text = NOT_MENTIONED
        refusal = text == NOT_MENTIONED

        return Answer(
            text=text,
            citations=[],
            used_context_chars=used,
            refusal=refusal,
            duration_seconds=duration,
            llm_prompt_tokens=prompt_tokens,
            llm_completion_tokens=completion_tokens,
            llm_total_tokens=total_tokens,
            llm_tokens_per_second=tok_per_sec,
            llm_gpu_layers=gpu_layers,
            llm_gpu_offload_supported=gpu_offload_supported,
        )
