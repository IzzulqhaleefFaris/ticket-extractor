# Local-First Structured Support Ticket Extractor

A local-first NLP pipeline that converts messy support tickets into validated, database-ready rows using **Ollama** (JSON Schema + `temperature=0`), **Pydantic** validation, bounded self-correction retries, a **JSONL dead-letter queue**, and idempotent **SQLite** upserts.

## Why This Exists
LLMs are flexible on noisy text, but unvalidated outputs can break parsers or corrupt tables. This project wraps local extraction in deterministic checks, error recovery, and benchmarkable metrics.

## Architecture
```text
data/sample_tickets.jsonl
  -> Ollama (format=JSON Schema, temperature=0)
  -> Pydantic validation
       ├── Pass -> SQLite (data/tickets.db, idempotent upsert)
       └── Fail (after retries) -> Dead-letter queue (data/failed_tickets.jsonl)

data/gold_labels.jsonl + src/eval.py -> data/eval_report.json
```

## Project Structure
```text
ticket-extractor/
├── data/
│   ├── sample_tickets.jsonl
│   └── gold_labels.jsonl
├── src/
│   ├── schema.py
│   ├── extractor.py
│   ├── store.py
│   └── eval.py
├── .gitignore
└── README.md
```

## Setup
```text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull <your-model> -> Access to https://ollama.com/library
```

## Usage
```text
# Run batch extraction and upsert valid records into SQLite
python src/extractor.py

# Benchmark against hand-labeled gold tickets
python src/eval.py
```

## Evaluation Results (115 tickets)
| Model | Schema Pass % | Retry % | Category Acc % | Severity Acc % | Avg Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| qwen2.5:7b | 100.0 | 1.7 | 66.7 | 73.3 | 1131.5 | 1347.4 |
| llama3.2:latest | 100.0 | 2.6 | 60.0 | 46.7 | 624.7 | 685.0 |