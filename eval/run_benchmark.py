"""Run the full eval/dataset.json question set through the RAG pipeline for
every provider, score each answer, and write raw + summary results.

Run: python -m eval.run_benchmark
(or: docker compose run --rm benchmark)
"""
import argparse
import json
import pathlib
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

from eval.metrics import score_answer
from providers import FREE_TIER_PROVIDERS, get_provider
from rag.pipeline import answer_question

DATASET_PATH = pathlib.Path(__file__).resolve().parent / "dataset.json"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"


def run(providers: list[str], judge_provider_name: str | None, top_k: int = 5) -> list[dict]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    judge_provider = None
    if judge_provider_name:
        try:
            judge_provider = get_provider(judge_provider_name)
        except Exception as exc:  # noqa: BLE001 - judge is a nice-to-have, not fatal
            print(f"WARNING: judge provider '{judge_provider_name}' unavailable ({exc}); skipping LLM-judge scoring")

    rows = []
    for provider_name in providers:
        for q in dataset:
            result = answer_question(q["question"], provider_name, top_k=top_k)
            retrieved_articles = {c["article_num"] for c in result.retrieved_chunks}
            response = result.response

            scores = score_answer(q, response.text, retrieved_articles, judge_provider=judge_provider)

            rows.append({
                "question_id": q["id"],
                "language": q["language"],
                "type": q["type"],
                "provider": provider_name,
                "model": response.model,
                "question": q["question"],
                "answer": response.text,
                "retrieved_articles": sorted(retrieved_articles),
                "expected_articles": q["expected_articles"],
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "ttft_seconds": response.ttft_seconds,
                "total_seconds": response.total_seconds,
                "cost_usd": response.cost_usd,
                "error_type": response.error_type,
                "error_message": response.error_message,
                **scores,
            })
            status = "OK" if response.ok else f"FAILED ({response.error_type})"
            print(f"[{provider_name}] {q['id']} ({q['language']}/{q['type']}): {status}")

    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for provider_name in {r["provider"] for r in rows}:
        provider_rows = [r for r in rows if r["provider"] == provider_name]
        n = len(provider_rows)
        ok_rows = [r for r in provider_rows if r["error_type"] is None]
        failed = n - len(ok_rows)

        def avg(key, rows_subset=ok_rows):
            values = [r[key] for r in rows_subset if r.get(key) is not None]
            return sum(values) / len(values) if values else None

        citation_scored = [r for r in ok_rows if r.get("citation_correct") is not None]
        judge_scored = [r for r in ok_rows if r.get("llm_judge_score") is not None]

        summary[provider_name] = {
            "n_questions": n,
            "n_failed": failed,
            "failure_rate": failed / n if n else None,
            "citation_accuracy": (
                sum(1 for r in citation_scored if r["citation_correct"]) / len(citation_scored)
                if citation_scored else None
            ),
            "hallucination_rate": avg("hallucinated") if any("hallucinated" in r for r in ok_rows) else None,
            "avg_embedding_similarity": avg("embedding_similarity"),
            "avg_llm_judge_score": (sum(r["llm_judge_score"] for r in judge_scored) / len(judge_scored)) if judge_scored else None,
            "avg_ttft_seconds": avg("ttft_seconds"),
            "avg_total_seconds": avg("total_seconds"),
            "avg_prompt_tokens": avg("prompt_tokens"),
            "avg_completion_tokens": avg("completion_tokens"),
            "total_cost_usd": sum(r["cost_usd"] for r in provider_rows),
        }
    # hallucination_rate above used avg() on booleans which works (True=1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", nargs="+", default=FREE_TIER_PROVIDERS)
    parser.add_argument("--judge-provider", default="gemini", help="Provider used for the secondary LLM-judge score; pass '' to disable")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    judge = args.judge_provider or None
    rows = run(args.providers, judge, top_k=args.top_k)
    summary = summarize(rows)

    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = RESULTS_DIR / f"raw_{timestamp}.json"
    summary_path = RESULTS_DIR / f"summary_{timestamp}.json"
    latest_raw = RESULTS_DIR / "raw_latest.json"
    latest_summary = RESULTS_DIR / "summary_latest.json"

    for path in (raw_path, latest_raw):
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in (summary_path, latest_summary):
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote {raw_path} and {summary_path}")


if __name__ == "__main__":
    main()
