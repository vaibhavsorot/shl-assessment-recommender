# Conversational SHL Assessment Recommender

FastAPI service that takes a recruiter from a vague hiring need to a grounded shortlist of SHL
Individual Test Solutions, through dialogue. See [APPROACH.md](APPROACH.md) for design decisions
and [CONTRACT.md](CONTRACT.md) for the submission rules it follows.

## Run locally

```bash
cp .env.example .env          # fill in OPENAI_API_KEY and OPENAI_BASE_URL (never commit .env)
pip install -r requirements.txt
set -a; source .env; set +a
uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

Docker:

```bash
docker build -t shl-recommender .
docker run --rm -p 8000:8000 --env-file .env shl-recommender
```

## API

- `GET /health` → `{"status": "ok"}`
- `POST /chat` with `{"messages": [{"role": "user", "content": "..."}]}` →
  `{"reply": str, "recommendations": [{"name", "url", "test_type"}], "end_of_conversation": bool}`

## Layout

```
app/
  main.py        FastAPI app, error handling that always returns the response schema
  agent.py       stateless agent: routing policy, recommend / compare / refuse / end flows
  prompts.py     the three LLM prompts (analyze, select, compare), each returning JSON
  retrieval.py   BM25 + Chroma (text-embedding-3-small) hybrid search with reciprocal-rank fusion
  catalog.py     catalog loading, test-type codes, name/alias/URL grounding
  llm.py         OpenAI-compatible client (OPENAI_BASE_URL), JSON parsing, proxy-firewall-safe payloads
  config.py      env vars (OPENAI_API_KEY, OPENAI_BASE_URL, PORT only) and time budget
data/shl_product_catalog.json   unmodified catalog from the starter repo
eval/evaluate.py                simulated-user traces (Recall@5) + behaviour probes
eval/traces.json                the 10 sample cases converted to persona traces
tests/test_api.py               offline tests (no network; exercise the fallbacks)
```

## Evaluate

```bash
python -m pytest -q tests                       # offline, no API calls
python eval/evaluate.py                         # live: traces + probes (uses the API key)
python eval/evaluate.py --url http://localhost:8000
./scripts/validate_submission.sh                # contract check (needs docker, curl, jq)
```
