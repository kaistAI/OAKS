"""Score OAKS predictions produced by run_inference_vllm.py.

Example:
    python src/evaluate.py \
        --corpus-file data/oaks-babi/oaks-b.128k_split_2k.json \
        --predictions path/to/output/babi.jsonl

Metrics follow the paper: every metric is a fraction of a question's time intervals, averaged over questions.
A "phase" is a maximal run of consecutive intervals that share the same ground-truth answer.
    ACC  intervals answered correctly
    AL   Acquisition Latency: wrong intervals before the first correct one in a phase
    DS   Distraction Susceptibility: wrong intervals after the first correct one in a phase
    PM   Phase Miss rate: intervals in phases that are never answered correctly
ACC + AL + DS + PM = 100%.
"""
import argparse
import json
import re
import string
from collections import defaultdict
from itertools import groupby

METRICS = ("ACC", "AL", "DS", "PM")

# Upper bounds on the number of phases per question for the sparse / moderate groups; the rest are frequent.
PHASE_BOUNDS = {"babi": (3, 5), "novel": (3, 4)}


def load_gold(corpus_file: str):
    """Return (gold, groups, is_novel).

    gold:   {question_id: {chunk_idx: [accepted answers]}}; the first accepted answer defines the phases
    groups: {question_id: question type (OAKS-BABI) or book length (OAKS-Novel)}
    """
    with open(corpus_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    gold, groups = {}, {}
    is_novel = False
    for item in data:
        num_chunks = len(item["data"]["chunks"])
        for qa in item["data"]["qas"].values():
            qid = qa["question_id"]
            if "options" in qa:
                is_novel = True
                gold[qid] = {int(c): [chr(ord("A") + qa["options"].index(a))] for c, a in qa["chunk_to_answer"].items()}
                groups[qid] = "short" if num_chunks <= 64 else "mid" if num_chunks <= 128 else "long"
            else:
                gold[qid] = {int(c): a for c, a in qa["chunk_to_answer"].items()}
                groups[qid] = qa["question_type"]
    return gold, groups, is_novel


def load_predictions(paths):
    """Return {question_id: {chunk_idx: generated text}}. The first prediction wins if an id is repeated."""
    predictions = defaultdict(dict)
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                book_id, chunk_idx, question_idx = item["doc_id"].split("_")
                predictions[f"{book_id}_{question_idx}"].setdefault(int(chunk_idx), item["generated_answer"])
    return predictions


def extract_answer(prediction: str, is_novel: bool) -> str:
    """Take the text after the last "Answer:" marker; for OAKS-Novel, the first option letter in it."""
    parts = re.split(r'(?:(?:["\'*#]*|###\s+)answer["\'*#]*\s*:)', prediction, flags=re.IGNORECASE)
    if is_novel:
        match = re.search(r"\b[A-Z]\b", parts[-1]) if len(parts) > 1 else None
        return match.group(0) if match else ""
    return parts[-1].strip() if len(parts) > 1 else prediction


def normalize(text, is_novel: bool) -> str:
    text = "".join(ch for ch in str(text).lower() if ch not in string.punctuation)
    if not is_novel:
        text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def is_correct(prediction: str, answers, is_novel: bool) -> bool:
    answer = extract_answer(prediction, is_novel)
    return answer != "" and normalize(answer, is_novel) in {normalize(a, is_novel) for a in answers}


def score_question(gold, predictions, is_novel: bool):
    """Score one question over the intervals that have a prediction. Returns (metrics, number of phases)."""
    intervals = [(gold[c][0], is_correct(predictions[c], gold[c], is_novel)) for c in sorted(gold) if c in predictions]
    counts = dict.fromkeys(METRICS, 0)
    num_phases = 0
    for _, phase in groupby(intervals, key=lambda x: x[0]):
        correct = [c for _, c in phase]
        num_phases += 1
        if True in correct:
            latency = correct.index(True)
            counts["ACC"] += sum(correct)
            counts["AL"] += latency
            counts["DS"] += len(correct) - latency - sum(correct)
        else:
            counts["PM"] += len(correct)
    return {m: counts[m] / len(intervals) for m in METRICS}, num_phases


def evaluate(corpus_file: str, prediction_files):
    """Return {group name: {"n": number of questions, "ACC": ..., "AL": ..., "DS": ..., "PM": ...}}."""
    gold, groups, is_novel = load_gold(corpus_file)
    predictions = load_predictions(prediction_files)

    expected = sum(len(chunks) for chunks in gold.values())
    found = sum(c in predictions.get(qid, {}) for qid, chunks in gold.items() for c in chunks)
    if found == 0:
        raise SystemExit("No prediction matches the corpus. Check that --corpus-file is the file used for inference.")
    if found < expected:
        print(f"WARNING: {expected - found} of {expected} predictions are missing; scoring only the ones found.")

    sparse, moderate = PHASE_BOUNDS["novel" if is_novel else "babi"]
    scores = defaultdict(list)
    for qid in gold:
        if not any(c in predictions.get(qid, {}) for c in gold[qid]):
            continue
        metrics, num_phases = score_question(gold[qid], predictions[qid], is_novel)
        frequency = "sparse" if num_phases <= sparse else "moderate" if num_phases <= moderate else "frequent"
        for name in ("all", f"transitions/{frequency}", f"{'length' if is_novel else 'type'}/{groups[qid]}"):
            scores[name].append(metrics)

    return {
        name: {"n": len(rows), **{m: sum(r[m] for r in rows) / len(rows) for m in METRICS}}
        for name, rows in sorted(scores.items())
    }


def main():
    parser = argparse.ArgumentParser(description="Score OAKS predictions (ACC, AL, DS, PM)")
    parser.add_argument("--corpus-file", required=True, help="OAKS dataset JSON file used for inference")
    parser.add_argument("--predictions", required=True, nargs="+", help="Output JSONL file(s) of run_inference_vllm.py")
    args = parser.parse_args()

    results = evaluate(args.corpus_file, args.predictions)
    print(f"{'group':<24}{'n':>6}" + "".join(f"{m:>8}" for m in METRICS))
    for name, row in results.items():
        print(f"{name:<24}{row['n']:>6}" + "".join(f"{100 * row[m]:>8.1f}" for m in METRICS))


if __name__ == "__main__":
    main()
