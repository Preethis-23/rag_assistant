from __future__ import annotations

from datetime import date
from pathlib import Path

from ragassist.learning import LocalLearner
from ragassist.rag import (
    _classify_question,
    _compute_age_years,
    _extract_dob,
    _fast_extract,
)
from ragassist.types import Chunk


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            source_path="resume.pdf",
            page_hint="page 1",
            text=(
                "Jane Doe\n"
                "Email: jane.doe@example.com\n"
                "Phone: +1 555-234-5678\n"
                "DOB: 1998-05-15\n"
                "Projects: Voice Assistant, Echo Voice Replica\n"
                "LeetCode: jane_23\n"
            ),
            chunk_index=0,
        )
    ]


def test_classify_question_categories() -> None:
    assert _classify_question("Summarize this resume") == "summary"
    assert _classify_question("How old is the candidate?") == "age"
    assert _classify_question("Compare both resumes") == "compare"
    assert _classify_question("List all skills in a table") == "table"
    assert _classify_question("What are their skills?") == "skills"


def test_fast_extract_email_phone_and_person_name() -> None:
    chunks = _sample_chunks()

    email_ans = _fast_extract(question="What is the candidate email?", sources=chunks)
    assert email_ans is not None
    assert email_ans.text == "jane.doe@example.com"
    assert len(email_ans.citations) == 1

    phone_ans = _fast_extract(question="What is the contact phone number?", sources=chunks)
    assert phone_ans is not None
    assert "555-234-5678" in phone_ans.text

    name_ans = _fast_extract(question="What is the applicant's name?", sources=chunks)
    assert name_ans is not None
    assert name_ans.text == "Jane Doe"


def test_fast_extract_does_not_misfire_on_non_person_entities() -> None:
    chunks = _sample_chunks()
    assert _fast_extract(question="Name the voice cloning project built by the candidate.", sources=chunks) is None
    assert _fast_extract(question="What is the candidate's LeetCode username?", sources=chunks) is None
    assert _fast_extract(question="Name the candidate's voice assistant project.", sources=chunks) is None


def test_dob_extraction_and_age_calculation() -> None:
    chunks = _sample_chunks()
    dob = _extract_dob(chunks)
    assert dob == date(1998, 5, 15)
    assert _compute_age_years(dob, today=date(2026, 5, 14)) == 27
    assert _compute_age_years(dob, today=date(2026, 5, 15)) == 28


def test_local_learner_updates_and_clamps_alpha(tmp_path: Path) -> None:
    learner = LocalLearner(tmp_path / "learning.json")
    start_alpha = learner.weights.alpha
    learner.record_feedback(helpful=True)
    assert learner.weights.alpha == round(min(0.95, start_alpha + 0.02), 6) or learner.weights.alpha > start_alpha

    for _ in range(50):
        learner.record_feedback(helpful=False)
    assert learner.weights.alpha == 0.30

    for _ in range(50):
        learner.record_feedback(helpful=True)
    assert learner.weights.alpha == 0.95
