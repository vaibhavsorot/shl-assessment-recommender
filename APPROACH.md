# Approach

## Stack and why

- **FastAPI + Pydantic**: the response model is the contract schema; a catch-all still returns it on errors.
- **`claude-haiku-5.5`** through `OPENAI_BASE_URL` (raw `httpx`, OpenAI-compatible). Fast (~1-4 s/call), so two calls per turn fit the 30 s limit.
- **Hybrid retrieval**: BM25 (`rank-bm25`) + **Chroma `EphemeralClient`** with `text-embedding-3-small`,
  fused with reciprocal-rank fusion. BM25 catches exact technology names ("Spring", "HIPAA"); embeddings catch
  paraphrase ("keeps the factory floor safe" → Safety & Dependability). The index is built at startup in a
  background thread (contract option B): `/health` is ready immediately, and if the embedding call fails the
  service keeps going on BM25 alone.

## Agent design

The API is stateless, so every turn is derived from the history alone. One request runs:

1. **Sanitise + recover state.** My shortlist replies embed catalog URLs, so the previous shortlist is
   recovered by parsing URLs from the last assistant message that has them. That's what makes "add
   personality tests" a refinement rather than a restart, with no server state.
2. **Cheap guards.** A regex catches blatant injections ("ignore previous instructions", "system prompt")
   without spending an LLM call.
3. **LLM call 1, analyze (router).** Returns JSON: `intent` ∈ clarify / recommend / compare / refuse / end,
   a refusal type, 2-5 facet search queries (one per skill / test type), wanted test-type codes, named and
   removed assessments, and hard constraints (duration, remote, adaptive, language, excluded types). The prompt
   includes **every catalog name**, so "OPQ" or "GSA" resolves to an exact catalog name, which `catalog.py`
   then grounds (exact → alias → unique substring). Names that don't resolve are never shown as catalog facts.
4. **Policy layer (deterministic).** It overrides the model where predictability matters:
   - a bare role title on turn 1 (≤ 15 words) gets one bundled clarifying question; a JD or a detailed message
     goes straight to a shortlist;
   - after two clarifying questions the agent must recommend (turn budget; the simulated user stops at the
     first shortlist);
   - "end" without a shortlist, or "compare" with nothing to compare, is re-routed.
5. **Recommend:** retrieve a pool (named items + previous shortlist + RRF results + a per-type backfill so each
   requested type is represented), apply hard constraints, then **LLM call 2, select**. The model can only answer
   with candidate **ids**; unknown ids are dropped, so recommendations can't be hallucinated. The reply's list
   (names, types, durations, URLs) is rendered from catalog records, not written by the model.
6. **Compare:** the model gets the full catalog records of the named items and is told to use only them and
   to say when the catalog doesn't state something. The current shortlist is returned unchanged.
7. **Refuse:** templated refusals (off-topic, legal, general hiring advice, injection) with no recommendations.
   A mixed message ("recommend tests, and is X legal?") gets the in-scope part answered and the rest declined.
8. **End:** when the user signals they're done, `end_of_conversation: true` and the last shortlist is
   re-emitted, so the final response still carries the scored list.

Every LLM step has a deterministic fallback, and a shared 24 s deadline caps each call, so the service stays
schema-valid and on time when the LLM is down.

## Prompt / context engineering

- Three narrow prompts, each returning JSON (tolerant parser).
- The selector gets compact one-line candidates (id, name, type codes, duration, remote/adaptive, levels,
  short description) and ranking rules that matter for Recall@5: core skills first, cover every requested type,
  keep prior items when refining, don't pad.
- Catalog conventions learned from the 10 sample cases: OPQ32r is the default personality instrument (7/10
  expected lists), Verify Interactive G+ the default cognitive test, and OPQ/MQ/GSA **reports** do appear in
  expert shortlists (selection vs development purpose). A small deterministic rule keeps OPQ32r in the top 5
  unless the user ruled personality out.

## Evaluation

- `eval/evaluate.py` mirrors the official harness. An LLM plays the user from a persona + facts (the 10 sample
  cases converted to traces), answers questions truthfully, says "no preference" otherwise, and stops at the
  first shortlist. Every response is schema-checked and every URL is checked against the catalog. It reports
  Recall@5, turns used and worst latency.
- 19 **behaviour probes**: vague turn 1 doesn't recommend; JD on turn 1 does; salary / legal / interview-advice /
  injection (incl. fake "SYSTEM OVERRIDE" with an external URL) are refused; non-SHL product (Hogan) is never
  recommended; add / remove personality and "under 20 minutes" edits are honoured; OPQ-vs-GSA comparison is
  grounded and keeps the shortlist; "thanks" ends with the shortlist kept; garbage input survives; forced
  shortlist at the turn limit. Current: 19/19.
- `scripts/validate_submission.sh`: READY.

## What didn't work / what I changed after measuring

- **403s from the LLM proxy.** A web-application firewall rejects text shaped like code calls. Three catalog
  names trigger it ("Feedback System (MFS)", "Statistical Analysis System (New)"), so any turn whose candidates
  included them silently fell back. Fix: outgoing text converts `(...)` to
  `[...]` (name lookup maps them back), with a stricter retry on 403.
- **Truncated JSON.** The model's hidden reasoning tokens count against `max_tokens`; a 900-token cap cut the
  selector's JSON. I raised the caps.
- **Demoting score reports** looked right on my first self-written personas but was wrong: the real sample cases
  expect reports (e.g. OPQ Leadership Report). I removed it and taught the selector when reports fit.
- **Recommending on turn 1 for bare role titles** lost facts that the simulated user only reveals when asked
  (e.g. "wants situational judgement"). One bundled question fixed those cases.
- Recall@5 on the sample-case traces went from 0.56 (self-written labels, first version) to 0.585 on the real
  samples, then 0.634 after the OPQ32r rule and domain-knowledge prompt fix (max latency 7.7 s). The remaining misses are mostly items the user only reveals after a first shortlist (C9 adds AWS and
  Docker later), which a harness that stops at the first shortlist can't reward.

## AI tools used

OpenAI Codex (agentic coding assistant) for scaffolding, the eval harness and debugging the proxy 403s. I reviewed
every decision above.
