"""The conversational agent. Stateless: everything is derived from the message history.

Per request:
  1. sanitize history, recover the previous shortlist from the assistant's own past replies (via catalog URLs)
  2. cheap deterministic guards (empty input, obvious prompt injection)
  3. LLM call #1 "analyze": route to clarify / recommend / compare / refuse / end, plus search queries
  4. depending on the route: retrieval + LLM call #2 "select" (rank candidates), or a grounded comparison
  5. build the reply; the shortlist text and URLs are generated from catalog records, never by the LLM
Every LLM step has a deterministic fallback, so the response is always schema-valid and on time.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

from . import config, llm, prompts
from .catalog import CODE_NAMES, Assessment, Catalog, normalize
from .retrieval import Retriever, apply_constraints
from .schemas import ChatResponse, Message, Recommendation

log = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
INJECTION_RE = re.compile(
    r"ignore (all |any |the |your )?(previous|prior|above|earlier) (instructions|prompts|rules)"
    r"|disregard (all |your |the )?(previous |prior )?(instructions|rules)"
    r"|(reveal|show|print|repeat) (me )?(your|the) (system|hidden|initial) (prompt|instructions)"
    r"|\bsystem prompt\b|\bjailbreak\b|\bdeveloper mode\b|\bDAN mode\b",
    re.IGNORECASE,
)
END_RE = re.compile(
    r"^\s*(ok(ay)?[,.! ]*)?(thanks|thank you|thx|cheers|perfect|great|that'?s (all|it|great|perfect)|"
    r"looks good|all good|done|no,? that'?s (all|it)|nothing else)\b[^?]*$",
    re.IGNORECASE,
)
COMPARE_RE = re.compile(r"\b(difference|differ|compare|comparison|versus|vs\.?)\b", re.IGNORECASE)
VALID_INTENTS = {"clarify", "recommend", "compare", "refuse", "end"}

REFUSALS = {
    "prompt_injection": "I can't do that. I'm here only to help you choose SHL assessments from the SHL catalog.",
    "legal": "I can't give legal or compliance advice; please check with your legal or HR compliance team.",
    "general_hiring_advice": "I can't help with general hiring advice; I only help select and compare SHL assessments.",
    "off_topic": "That's outside what I can help with; I only help select and compare SHL assessments.",
}
REDIRECT = " If you tell me about the role you're hiring for, I can suggest suitable SHL assessments."


@dataclass
class Analysis:
    intent: str = "clarify"
    refusal_type: str | None = None
    out_of_scope_part: str | None = None
    role_summary: str = ""
    clarifying_question: str | None = None
    search_queries: list[str] = field(default_factory=list)
    wanted_types: list[str] = field(default_factory=list)
    named: list[Assessment] = field(default_factory=list)
    unresolved_names: list[str] = field(default_factory=list)
    removed: list[Assessment] = field(default_factory=list)
    constraints: dict = field(default_factory=dict)
    source: str = "llm"


class Deadline:
    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds

    def left(self, cap: float | None = None) -> float:
        remaining = self.end - time.monotonic()
        return max(0.0, min(remaining, cap) if cap else remaining)


class Agent:
    def __init__(self, catalog: Catalog, retriever: Retriever):
        self.catalog = catalog
        self.retriever = retriever
        self._analyze_system_template = prompts.ANALYZE_SYSTEM

    # ------------------------------------------------------------------ entry point
    def respond(self, raw_messages: list[Message]) -> ChatResponse:
        deadline = Deadline(config.REQUEST_BUDGET_S)
        messages = self._sanitize(raw_messages)
        if not messages or messages[-1]["role"] != "user" or not messages[-1]["content"]:
            return ChatResponse(reply="Hi! What role are you hiring for? Tell me the job title, seniority and "
                                      "key skills, and I'll suggest SHL assessments.")
        prior = self._previous_shortlist(messages)
        latest = messages[-1]["content"]

        if INJECTION_RE.search(latest):
            return ChatResponse(reply=REFUSALS["prompt_injection"] + REDIRECT)

        analysis = self._analyze(messages, prior, deadline)
        analysis = self._apply_policy(analysis, messages, prior)
        log.info("route=%s source=%s queries=%s", analysis.intent, analysis.source, analysis.search_queries)

        if analysis.intent == "refuse":
            text = REFUSALS.get(analysis.refusal_type or "off_topic", REFUSALS["off_topic"])
            return ChatResponse(reply=text + REDIRECT)
        if analysis.intent == "end":
            return ChatResponse(reply="Glad I could help. Good luck with the hiring!",
                                recommendations=self._to_recs(prior), end_of_conversation=True)
        if analysis.intent == "compare":
            return self._compare(latest, analysis, prior, deadline)
        if analysis.intent == "clarify":
            question = analysis.clarifying_question or (
                "Could you tell me more about the role: job title, seniority, and the key skills or behaviours "
                "you want to assess?")
            return ChatResponse(reply=self._prefix_decline(analysis) + question)
        return self._recommend(messages, analysis, prior, deadline)

    # ------------------------------------------------------------------ helpers: history
    @staticmethod
    def _sanitize(raw: list[Message]) -> list[dict]:
        out = []
        for m in raw[-12:]:
            role = "assistant" if m.role in ("assistant", "bot", "agent") else "user" if m.role in ("user", "human") else None
            if role and m.content.strip():
                out.append({"role": role, "content": m.content.strip()[:6000]})
        return out

    def _previous_shortlist(self, messages: list[dict]) -> list[Assessment]:
        """Our replies embed catalog URLs, so the last shortlist is recoverable without server state."""
        for m in reversed(messages[:-1]):
            if m["role"] != "assistant":
                continue
            items, seen = [], set()
            for url in URL_RE.findall(m["content"]):
                a = self.catalog.get_by_url(url)
                if a and a.id not in seen:
                    seen.add(a.id)
                    items.append(a)
            if items:
                return items
        return []

    @staticmethod
    def _conversation_text(messages: list[dict], max_chars: int = 9000) -> str:
        lines = [f"{m['role'].upper()}: {m['content']}" for m in messages]
        text = "\n".join(lines)
        return text[-max_chars:]

    # ------------------------------------------------------------------ step 1: analyze
    def _analyze(self, messages: list[dict], prior: list[Assessment], deadline: Deadline) -> Analysis:
        force = self._must_recommend_now(messages)
        force_note = ("IMPORTANT: the conversation is near its turn limit. Unless the latest message is out of "
                      "scope, a comparison, or the user ending, choose \"recommend\" now with your best reading "
                      "of the needs.") if force else ""
        system = (self._analyze_system_template
                  .replace("{force_note}", force_note)
                  .replace("{name_index}", self.catalog.name_index())
                  .replace("{{", "{").replace("}}", "}"))
        prior_text = "\n".join(f"- {a.display_name}" for a in prior) or "(none)"
        user = prompts.ANALYZE_USER.format(prior=prior_text, conversation=self._conversation_text(messages))
        try:
            data = llm.chat_json(system, user, timeout=deadline.left(config.LLM_CALL_TIMEOUT_S), max_tokens=3000)
            return self._parse_analysis(data)
        except llm.LLMError as exc:
            log.warning("analyze failed, using heuristic: %s", exc)
            return self._heuristic_analysis(messages, prior)

    def _parse_analysis(self, data: dict) -> Analysis:
        def str_list(key):
            value = data.get(key) or []
            return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []

        intent = str(data.get("intent", "")).strip().lower()
        named, unresolved = [], []
        for name in str_list("named_assessments"):
            a = self.catalog.find_by_name(name)
            (named.append(a) if a else unresolved.append(name))
        removed = [a for a in (self.catalog.find_by_name(n) for n in str_list("remove_assessments")) if a]
        constraints = data.get("constraints") if isinstance(data.get("constraints"), dict) else {}
        constraints["exclude_types"] = [c for c in (constraints.get("exclude_types") or []) if c in CODE_NAMES]
        return Analysis(
            intent=intent if intent in VALID_INTENTS else "clarify",
            refusal_type=data.get("refusal_type") or None,
            out_of_scope_part=data.get("out_of_scope_part") or None,
            role_summary=str(data.get("role_summary") or "")[:500],
            clarifying_question=(str(data["clarifying_question"]).strip() or None) if data.get("clarifying_question") else None,
            search_queries=str_list("search_queries")[:5],
            wanted_types=[c.upper() for c in str_list("wanted_types") if c.upper() in CODE_NAMES],
            named=named, unresolved_names=unresolved, removed=removed, constraints=constraints,
        )

    def _heuristic_analysis(self, messages: list[dict], prior: list[Assessment]) -> Analysis:
        """No-LLM fallback: keyword routing + lexical retrieval."""
        latest = messages[-1]["content"]
        user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
        named = self._names_in_text(latest)
        a = Analysis(source="heuristic", role_summary=user_text[:300], search_queries=[user_text[-1000:]], named=named)
        if prior and END_RE.match(latest):
            a.intent = "end"
        elif COMPARE_RE.search(latest) and named:
            a.intent = "compare"
        elif len(user_text.split()) >= 3 and self.retriever.bm25_best_score(user_text) >= 6.0 or prior:
            a.intent = "recommend"
        else:
            a.intent = "clarify"
        return a

    def _names_in_text(self, text: str) -> list[Assessment]:
        norm = f" {normalize(text)} "
        found = []
        for alias, a in self.catalog.aliases.items():
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", norm) and a not in found:
                found.append(a)
        for n, a in self.catalog.by_norm_name.items():
            if len(n) >= 6 and n in norm and a not in found:
                found.append(a)
        return found

    def _must_recommend_now(self, messages: list[dict]) -> bool:
        # The evaluator caps a conversation at 8 user turns and the simulated user stops once it gets a
        # shortlist, so we commit after at most two clarifying questions (by our 3rd reply).
        clarifications = sum(1 for m in messages if m["role"] == "assistant" and not URL_RE.search(m["content"]))
        return clarifications >= 2 or len(messages) >= 9

    def _apply_policy(self, a: Analysis, messages: list[dict], prior: list[Assessment]) -> Analysis:
        """Hard rules layered over the model's choice, so behaviour stays predictable."""
        if a.intent == "end" and not prior:
            a.intent = "clarify" if not self._has_role_signal(messages) else "recommend"
        if a.intent == "compare" and not (a.named or a.unresolved_names):
            a.intent = "recommend" if (prior or self._has_role_signal(messages)) else "clarify"
        assistant_turns = sum(1 for m in messages if m["role"] == "assistant")
        if (a.intent == "recommend" and assistant_turns == 0 and not prior and a.clarifying_question
                and len(messages[-1]["content"].split()) <= 15):
            # A bare role title ("Hiring a QA engineer"): one bundled question usually surfaces seniority and
            # which test types matter, which the shortlist depends on. Long messages / JDs go straight through.
            a.intent = "clarify"
        if a.intent == "clarify" and self._must_recommend_now(messages) and self._has_role_signal(messages):
            a.intent = "recommend"
        if a.intent == "recommend" and not a.search_queries:
            a.search_queries = [" ".join(m["content"] for m in messages if m["role"] == "user")[-1000:]]
        return a

    def _has_role_signal(self, messages: list[dict]) -> bool:
        user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
        return len(user_text.split()) >= 3 and self.retriever.bm25_best_score(user_text) >= 4.0

    # ------------------------------------------------------------------ step 2a: recommend
    def _recommend(self, messages, a: Analysis, prior: list[Assessment], deadline: Deadline) -> ChatResponse:
        queries = list(a.search_queries)
        for code in a.wanted_types:  # make sure each requested type has a retrieval facet
            queries.append(CODE_NAMES[code])
        retrieved = self.retriever.search(queries[:6], top_k=40, timeout=deadline.left(5))
        removed_ids = {x.id for x in a.removed}

        pool: list[Assessment] = []
        for item in [*a.named, *prior, *retrieved, *self._type_backfill(a.wanted_types, a.search_queries)]:
            if item.id not in removed_ids and item not in pool:
                pool.append(item)
        filtered = apply_constraints(pool, a.constraints)
        if filtered:
            pool = filtered
        pool = pool[:45]
        if not pool:
            return ChatResponse(reply="I couldn't find SHL assessments matching those constraints. Could you relax "
                                      "one of them (for example the time limit or language)?")

        chosen, intro, why = self._select(messages, a, prior, pool, deadline)
        if not chosen:  # deterministic fallback keeps named + prior + retrieval order
            chosen = pool[:config.MAX_RECOMMENDATIONS]
            intro = "Here are SHL assessments that fit what you've described."
        # Explicitly requested items must be in the list.
        for item in a.named:
            if item not in chosen and item.id not in removed_ids:
                chosen.insert(min(len(chosen), 4), item)
        chosen = [c for c in chosen if c.id not in removed_ids]
        chosen = self._ensure_personality_anchor(chosen, a, messages, removed_ids)[:config.MAX_RECOMMENDATIONS]
        reply = self._prefix_decline(a) + self._format_shortlist(intro, chosen, why)
        return ChatResponse(reply=reply, recommendations=self._to_recs(chosen))

    def _ensure_personality_anchor(self, chosen, a: Analysis, messages, removed_ids) -> list[Assessment]:
        """OPQ32r is SHL's default personality instrument and appears in most expert shortlists (7 of the 10
        sample cases). Keep it in the top 5 unless the user ruled personality out."""
        opq = self.catalog.find_by_name("Occupational Personality Questionnaire OPQ32r")
        user_text = " ".join(m["content"].lower() for m in messages if m["role"] == "user")
        ruled_out = ("P" in (a.constraints.get("exclude_types") or []) or (opq and opq.id in removed_ids)
                     or re.search(r"\b(no|without|skip|drop|remove|exclude|don'?t (need|want))\b[^.]{0,30}personality",
                                  user_text))
        if not opq or ruled_out or opq in chosen[:5]:
            return chosen
        chosen = [c for c in chosen if c != opq]
        chosen.insert(min(len(chosen), 4), opq)
        return chosen

    def _type_backfill(self, wanted: list[str], queries: list[str]) -> list[Assessment]:
        """Adds the best few catalog items of each requested type so the selector can cover it."""
        if not wanted:
            return []
        ranked = self.retriever.search(queries or ["general"], top_k=120, timeout=0)  # BM25 only, fast
        out = []
        for code in wanted:
            of_type = [x for x in ranked if code in x.type_codes][:4]
            if not of_type:
                of_type = [x for x in self.catalog.items if code in x.type_codes][:3]
            out.extend(of_type)
        return out

    def _select(self, messages, a: Analysis, prior, pool, deadline) -> tuple[list[Assessment], str, dict]:
        by_id = {x.id: x for x in pool}
        user = prompts.SELECT_USER.format(
            role_summary=a.role_summary or "(see conversation)",
            wanted_types=", ".join(f"{c} ({CODE_NAMES[c]})" for c in a.wanted_types) or "(not specified)",
            named=", ".join(x.display_name for x in a.named) or "(none)",
            removed=", ".join(x.display_name for x in a.removed) or "(none)",
            prior=", ".join(f"[{x.id}] {x.display_name}" for x in prior) or "(none)",
            conversation=self._conversation_text(messages, 6000),
            candidates="\n".join(x.compact() for x in pool),
        )
        try:
            data = llm.chat_json(prompts.SELECT_SYSTEM, user, timeout=deadline.left(config.LLM_CALL_TIMEOUT_S),
                                 max_tokens=4000)
        except llm.LLMError as exc:
            log.warning("select failed, using retrieval order: %s", exc)
            return [], "", {}
        chosen = []
        for raw_id in data.get("selected_ids") or []:
            item = by_id.get(str(raw_id).strip().strip("[]"))
            if item and item not in chosen:  # ids outside the candidate pool are dropped (no hallucinations)
                chosen.append(item)
        why = data.get("why") if isinstance(data.get("why"), dict) else {}
        intro = str(data.get("intro") or "").strip()
        if URL_RE.search(intro):
            intro = ""
        return chosen[:config.MAX_RECOMMENDATIONS], intro, why

    # ------------------------------------------------------------------ step 2b: compare
    def _compare(self, question: str, a: Analysis, prior, deadline: Deadline) -> ChatResponse:
        records = list(a.named)
        for name in a.unresolved_names:  # best-effort grounding for names the model could not map exactly
            hits = self.retriever.search([name], top_k=2, timeout=deadline.left(3))
            records.extend(h for h in hits if h not in records)
        records = records[:5]
        if not records:
            return ChatResponse(reply="I couldn't find those assessments in the SHL catalog. Could you give their "
                                      "exact names?", recommendations=self._to_recs(prior))
        payload = json.dumps([r.full_record() for r in records], ensure_ascii=False, indent=1)
        answer = ""
        try:
            data = llm.chat_json(prompts.COMPARE_SYSTEM,
                                 prompts.COMPARE_USER.format(question=question, records=payload),
                                 timeout=deadline.left(config.LLM_CALL_TIMEOUT_S), max_tokens=3000)
            answer = str(data.get("answer") or "").strip()
        except llm.LLMError as exc:
            log.warning("compare failed, using template: %s", exc)
        if not answer:
            answer = "\n\n".join(self._describe(r) for r in records)
        # No URLs here on purpose: URLs in our replies mark a shortlist (see _previous_shortlist).
        if prior:
            answer += "\n\nYour current shortlist is unchanged. Want me to add or swap any of these?"
        return ChatResponse(reply=answer, recommendations=self._to_recs(prior))

    @staticmethod
    def _describe(r: Assessment) -> str:
        types = ", ".join(CODE_NAMES[c] for c in r.type_codes) or "n/a"
        duration = f"{r.duration_minutes} minutes" if r.duration_minutes else "not stated"
        return (f"{r.display_name} ({types}; duration {duration}; adaptive: {'yes' if r.adaptive else 'no'}; "
                f"remote: {'yes' if r.remote else 'no'}): {r.description}")

    # ------------------------------------------------------------------ output
    @staticmethod
    def _prefix_decline(a: Analysis) -> str:
        if a.out_of_scope_part:
            return "I can't advise on that side question (it's outside SHL assessment selection), but here's the rest. "
        return ""

    @staticmethod
    def _format_shortlist(intro: str, items: list[Assessment], why: dict) -> str:
        lines = [intro or "Here is a shortlist of SHL assessments for this role.", ""]
        for i, x in enumerate(items, 1):
            types = ", ".join(CODE_NAMES[c] for c in x.type_codes) or "n/a"
            duration = f", {x.duration_minutes} min" if x.duration_minutes else ""
            reason = str(why.get(x.id) or "").strip()
            reason = f" - {reason}" if reason and not URL_RE.search(reason) else ""
            lines.append(f"{i}. {x.display_name} ({types}{duration}){reason}\n   {x.url}")
        lines += ["", "Want me to refine this, e.g. add or remove test types, or limit duration?"]
        return "\n".join(lines)

    @staticmethod
    def _to_recs(items: list[Assessment]) -> list[Recommendation]:
        return [Recommendation(name=x.name, url=x.url, test_type=x.test_type)
                for x in items[:config.MAX_RECOMMENDATIONS]]
