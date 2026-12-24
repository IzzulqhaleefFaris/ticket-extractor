import json
import statistics
import time
from pathlib import Path
from extractor import extract_ticket


# Reads a JSONL file (one JSON object per line) into a list of dicts, ignoring blank lines.
def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


# Benchmarks a single Ollama model on schema validity, accuracy vs. gold labels, retries, and speed.
def evaluate_model(
    model: str,
    tickets_path: Path = Path("data/sample_tickets.jsonl"),
    gold_path: Path = Path("data/gold_labels.jsonl"),
    warmup: bool = True,
) -> dict:
    tickets = load_jsonl(tickets_path)
    # Build a lookup dictionary {ticket_id: gold_row} so we can quickly fetch the expected answer for each ticket.
    gold_by_id = {row["ticket_id"]: row for row in load_jsonl(gold_path)}

    # Run one untimed call first so Ollama loads the model into memory before we start measuring speed.
    if warmup and tickets:
        first = tickets[0]
        extract_ticket(first["ticket_id"], first["raw_text"], model=model, max_retries=1)

    # Counters for quality metrics, plus lists to store per-ticket speeds and wrong/failed results.
    total = len(tickets)
    passed = 0
    retried = 0
    category_correct = 0
    severity_correct = 0
    both_correct = 0
    latencies_ms: list[float] = []
    mismatches: list[dict] = []

    for row in tickets:
        tid = row["ticket_id"]
        # Measure how long (in milliseconds) the model takes to extract this ticket.
        start = time.perf_counter()
        outcome = extract_ticket(tid, row["raw_text"], model=model)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)

        # Track whether this ticket needed at least one retry to pass validation.
        if outcome.attempts > 1:
            retried += 1

        # If extraction failed all retries, record the error and move on to the next ticket.
        if outcome.extraction is None:
            mismatches.append({"ticket_id": tid, "error": outcome.error})
            continue

        passed += 1
        pred_cat = outcome.extraction.category
        pred_sev = outcome.extraction.severity
        gold = gold_by_id.get(tid)

        # If we have a gold (expected) answer for this ticket, compare the model's prediction against it.
        if gold:
            cat_ok = pred_cat == gold["category"]
            sev_ok = pred_sev == gold["severity"]
            if cat_ok:
                category_correct += 1
            if sev_ok:
                severity_correct += 1
            if cat_ok and sev_ok:
                both_correct += 1
            if not (cat_ok and sev_ok):
                # Save wrong predictions so we can inspect where the model disagreed with gold labels.
                mismatches.append(
                    {
                        "ticket_id": tid,
                        "pred": {"category": pred_cat, "severity": pred_sev},
                        "gold": {"category": gold["category"], "severity": gold["severity"]},
                    }
                )

    # Count how many tickets actually have a matching gold label (used as denominator for accuracy).
    labeled_count = sum(1 for row in tickets if row["ticket_id"] in gold_by_id)
    # Average latency across all tickets.
    avg_ms = statistics.mean(latencies_ms) if latencies_ms else 0.0
    # 95th percentile latency: 95% of tickets finished faster than this time (catches slow outliers).
    p95_ms = (
        sorted(latencies_ms)[max(0, int(0.95 * len(latencies_ms)) - 1)]
        if latencies_ms
        else 0.0
    )

    # Return all metrics as percentages/milliseconds rounded to 1 decimal place.
    return {
        "model": model,
        "total_tickets": total,
        "schema_pass_rate": round((passed / total) * 100, 1) if total else 0.0,
        "retry_rate": round((retried / total) * 100, 1) if total else 0.0,
        "category_accuracy": round((category_correct / labeled_count) * 100, 1) if labeled_count else 0.0,
        "severity_accuracy": round((severity_correct / labeled_count) * 100, 1) if labeled_count else 0.0,
        "exact_match_accuracy": round((both_correct / labeled_count) * 100, 1) if labeled_count else 0.0,
        "avg_latency_ms": round(avg_ms, 1),
        "p95_latency_ms": round(p95_ms, 1),
        "mismatches": mismatches,
    }


def main() -> None:
    # Ask the user which Ollama model(s) to benchmark (e.g., "qwen2.5:7b, llama3.2:3b").
    raw_models = input("Enter 1 or more Ollama models (comma-separated): ").strip()
    models = [m.strip() for m in raw_models.split(",") if m.strip()]

    # Run the evaluation for each requested model.
    reports = [evaluate_model(model=m) for m in models]

    # Print a quick side-by-side summary table in the terminal.
    print("\nModel | Pass % | Retry % | Cat Acc % | Sev Acc % | Avg ms | p95 ms")
    print("-" * 72)
    for r in reports:
        print(
            f"{r['model']} | {r['schema_pass_rate']} | {r['retry_rate']} | "
            f"{r['category_accuracy']} | {r['severity_accuracy']} | "
            f"{r['avg_latency_ms']} | {r['p95_latency_ms']}"
        )

    # Save the full JSON report (including per-ticket mismatches) to disk.
    out_path = Path("data/eval_report.json")
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nSaved detailed report to {out_path}")


if __name__ == "__main__":
    main()