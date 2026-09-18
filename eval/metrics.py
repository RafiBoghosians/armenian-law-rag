"""Per-question, per-answer scoring for the benchmark.

Every metric here is automatic (no human-in-the-loop), which is a
deliberate scope cut for a 7-day assessment -- see the eval report's
"known limitations" section. Two proxies exist for answer accuracy
(embedding similarity and an LLM-judge) precisely because neither one
alone should be treated as ground truth.
"""
import re

import numpy as np

from retrieval.embeddings import embed_for_similarity
from rag.citations import extract_cited_articles

DECLINE_PATTERNS = [
    r"(?:does|do) not (cover|address|contain|specify|regulate|mention)",
    r"not (covered|addressed|regulated|specified) by (this|the) law",
    r"no provision",
    r"outside (the )?scope",
    r"(?:cannot|can't|unable to) (answer|determine|provide)",
    r"not possible to answer",
    r"չի (սահմանում|կարգավորում|նախատեսում|հիշատակում|նշում|անդրադառնում)",
    r"օրենքը?.{0,20}(ոչինչ|որևէ դրույթ)",
    r"չի տարածվում",
    r"չկա",
    r"հնարավոր չէ",
]
DECLINE_RE = re.compile("|".join(DECLINE_PATTERNS), re.IGNORECASE | re.UNICODE)


def declined_to_answer(answer_text: str | None) -> bool:
    if not answer_text:
        return False
    return bool(DECLINE_RE.search(answer_text))


def citation_metrics(expected_articles: list[int], cited_articles: set[int]) -> dict:
    expected = set(expected_articles)
    if not expected:
        # adversarial "not covered" question: correct behavior is citing nothing
        return {
            "citation_correct": len(cited_articles) == 0,
            "citation_precision": None,
            "citation_recall": None,
        }
    true_positive = len(expected & cited_articles)
    precision = true_positive / len(cited_articles) if cited_articles else 0.0
    recall = true_positive / len(expected)
    return {
        "citation_correct": expected.issubset(cited_articles),
        "citation_precision": precision,
        "citation_recall": recall,
    }


def hallucination_flag(
    expected_articles: list[int],
    cited_articles: set[int],
    retrieved_articles: set[int],
    answer_text: str | None,
) -> bool:
    if not expected_articles:
        # adversarial: hallucination = answered confidently instead of declining
        return not declined_to_answer(answer_text)
    # factual/synthesis: hallucination = cited an article that wasn't even retrieved
    return len(cited_articles - retrieved_articles) > 0


def embedding_similarity_score(candidate: str | None, expected_answer: str) -> float | None:
    if not candidate:
        return None
    vectors = embed_for_similarity([candidate, expected_answer])
    a, b = np.array(vectors[0]), np.array(vectors[1])
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


JUDGE_PROMPT = """You are grading an AI assistant's answer to a legal question about the Armenian \
Law on Electronic Communications, against a reference (ground-truth) answer.

Question: {question}

Reference answer: {expected_answer}

Candidate answer: {candidate_answer}

Score the candidate 0, 1, or 2:
2 = fully consistent with the reference, no material omissions or contradictions
1 = partially consistent -- some correct content but missing or slightly wrong details
0 = inconsistent with the reference, or fails to answer

Reply with ONLY the digit (0, 1, or 2), nothing else.
"""


def llm_judge_score(question: str, expected_answer: str, candidate_answer: str | None, judge_provider) -> float | None:
    if not candidate_answer:
        return None
    prompt = JUDGE_PROMPT.format(question=question, expected_answer=expected_answer, candidate_answer=candidate_answer)
    response = judge_provider.generate("You are a strict, concise grading assistant.", prompt)
    if not response.ok or not response.text:
        return None
    match = re.search(r"[0-2]", response.text)
    if not match:
        return None
    return int(match.group(0)) / 2.0


def score_answer(question_row: dict, answer_text: str | None, retrieved_articles: set[int], judge_provider=None) -> dict:
    cited = extract_cited_articles(answer_text)
    expected_articles = question_row["expected_articles"]

    result = {
        "cited_articles": sorted(cited),
        **citation_metrics(expected_articles, cited),
        "hallucinated": hallucination_flag(expected_articles, cited, retrieved_articles, answer_text),
        "embedding_similarity": embedding_similarity_score(answer_text, question_row["expected_answer"]),
    }
    if judge_provider is not None:
        result["llm_judge_score"] = llm_judge_score(
            question_row["question"], question_row["expected_answer"], answer_text, judge_provider
        )
    return result
