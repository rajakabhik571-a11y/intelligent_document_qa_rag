"""
Small, reproducible RAG evaluation.
Metrics:
- Retrieval Hit@4: fraction of questions where the expected source file is retrieved.
- Keyword Coverage: fraction of expected answer keywords found in the generated answer.
These are lightweight project metrics, not a substitute for expert human evaluation.
"""
import json
from pathlib import Path
from rag import answer_question

DATASET = Path("evaluation/golden_dataset.json")

def main():
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    hits = 0
    keyword_scores = []
    print("Running RAG evaluation...\n")
    for case in cases:
        result = answer_question(case["question"], top_k=4)
        retrieved = {s["source"] for s in result["sources"]}
        hit = case["expected_source"] in retrieved
        hits += int(hit)
        answer_lower = result["answer"].lower()
        keywords = [word.lower() for word in case["expected_keywords"]]
        coverage = sum(word in answer_lower for word in keywords) / max(len(keywords), 1)
        keyword_scores.append(coverage)
        print(f"Question: {case['question']}")
        print(f"Expected source retrieved: {hit}")
        print(f"Keyword coverage: {coverage:.2f}")
        print(f"Answer: {result['answer']}\n")
    print("===== EVALUATION SUMMARY =====")
    print(f"Retrieval Hit@4: {hits / len(cases):.2%}")
    print(f"Average answer keyword coverage: {sum(keyword_scores) / len(keyword_scores):.2%}")
    print("Review the answers manually for factual correctness and citation quality.")

if __name__ == "__main__":
    main()
