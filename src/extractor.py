import json
from pathlib import Path
from ollama import chat, RequestError, ResponseError
from schema import TicketExtraction
from pydantic import ValidationError
from dataclasses import dataclass
from store import TicketStore

# Holds the result of trying to extract one ticket (either a valid extraction or an error).
@dataclass
class ExtractionOutcome:
    ticket_id: str
    extraction: TicketExtraction | None
    attempts: int
    error: str | None = None
    
def extract_ticket(
    ticket_id: str,
    raw_text: str,
    model: str,
    max_retries: int = 2,
    ) -> ExtractionOutcome:
        # Build the chat prompt: system rules + the raw support ticket from the user.
        messages: list[dict[str,str]] = [
            {
                "role": "system",
                "content": (
                    # Ask the model to extract facts only and return data matching the Pydantic schema.
                    "Extract structured support ticket fields from the user text."
                    "Return JSON matching the requested schema. Do not invent facts."
                ),
            },
            {"role": "user", "content": raw_text},
        ]
        
        # Convert the Pydantic model into a JSON Schema so Ollama knows the exact output format.
        schema = TicketExtraction.model_json_schema()
        last_error = ""
        
        # Run 1 initial attempt plus up to `max_retries` retries (e.g., 3 total attempts).
        for attempt in range (1, max_retries +2):
            try:
                # Call Ollama with structured output (`format=schema`) and no randomness (`temperature=0`).
                response = chat(
                    model=model,
                    messages = messages,
                    format = schema,
                    options = {"temperature": 0},
                )
                
                # Validate the returned JSON string against all Pydantic rules in schema.py.
                content = response.message.content or ""
                parsed = TicketExtraction.model_validate_json(content)
                return ExtractionOutcome(
                    ticket_id=ticket_id,
                    extraction=parsed,
                    attempts=attempt,
                )
                
            except (ValidationError, json.JSONDecodeError, RequestError, ResponseError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt <= max_retries:
                    # Feed the bad output and exact error back to the model so it can fix itself on the next try.
                    messages.append({"role": "assistant", "content": content if "content" in locals() else ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed validation ({last_error})."
                                "Return corrected JSON matching the schema only."
                            ),
                        }
                    )
        # All attempts failed; return the error so main() can log it without crashing.
        return ExtractionOutcome(
            ticket_id=ticket_id,
            extraction=None,
            attempts=max_retries+1,
            error=last_error,
        )

# Appends failed tickets to a "dead-letter" JSONL file so they can be inspected or retried later.
def append_dead_letter(
    path: Path,
    ticket_id: str,
    raw_text: str,
    model: str,
    outcome: ExtractionOutcome,
    ) -> None:
        # Create the parent folder (e.g., data/) if it does not exist yet.
        path.parent.mkdir (parents=True, exist_ok=True)
        record = {
            "ticket_id": ticket_id,
            "raw_text": raw_text,
            "model": model,
            "attempts": outcome.attempts,
            "error": outcome.error,
        }
        # Open in append mode ("a") so previous failure logs are preserved.
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

def main() -> None:
    model = 'qwen2.5:7b'
    tickets_path = Path("data/sample_tickets.jsonl")
    dlq_path = Path("data/failed_tickets.jsonl")
    
    # Open (or create) the SQLite database in data/tickets.db.
    store = TicketStore()
    
    # Use try/finally so the database connection always closes, even if an error happens.
    try:
        for line in tickets_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue  # Skip blank lines.
            row = json.loads(line)
            outcome = extract_ticket(row["ticket_id"], row["raw_text"], model=model)
            if outcome.extraction:
                # Valid extraction -> save or update the ticket in SQLite.
                store.upsert_ticket(
                    ticket_id=row["ticket_id"],
                    raw_text=row["raw_text"],
                    model=model,
                    extraction=outcome.extraction,
                    attempts=outcome.attempts,
                )
                print(
                    f"[OK] {outcome.ticket_id} (attempts={outcome.attempts}) -> "
                    f"{outcome.extraction.category}/{outcome.extraction.severity}"
                )
            else:
                # Failed all retries -> write to dead-letter log and continue with the next ticket.
                append_dead_letter(dlq_path, row["ticket_id"], row["raw_text"], model, outcome)
                print(f"[FAIL] {outcome.ticket_id} -> logged to {dlq_path}")
        print(f"Total rows in SQLite: {store.count_tickets()}")
    finally:
        store.close()

if __name__ == "__main__":
    main()