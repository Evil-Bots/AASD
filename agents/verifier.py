import ast
import json
import math
import operator
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pymupdf
from pydantic import BaseModel, Field
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message
from spade.template import Template

from agents.deduplicator import UniqueQuestion
from agents.extractor import ExtractedQuestion
from agents.llm_provider import get_llm_provider
from config import config

Verdict = Literal["correct", "corrected", "unconfirmed"]
CheckName = Literal["CheckDeterministic", "CheckTrustedSource", "None"]


# --- 1. Internal LLM schemas (CheckDeterministic, CheckTrustedSource, AssessAnswer) ---
class _CalculationSchema(BaseModel):
    is_calculation: bool = Field(description="true only if the numeric answer is obtained by a computation (formula, unit conversion, arithmetic)")
    expressions: list[str] = Field(
        description="Python arithmetic expressions computing the numeric answer (numbers, + - * / // % **, parentheses, "
        "math functions like sqrt, log2, ceil, floor, factorial). Normally ONE expression; give one per interpretation "
        "only if the question is genuinely ambiguous (e.g. decimal 10**12 vs binary 2**40 units). [] if not a calculation"
    )
    unit: str = Field(description="Unit of the result (e.g. 'm/s', 'B'), or '' if none")


class _TrustedCheckSchema(BaseModel):
    status: str = Field(description="'supported', 'contradicted' or 'not_covered'")
    correct_answer: str = Field(
        description="Answer according to the fragments; for closed questions copy exactly one option verbatim. '' if not_covered"
    )
    fragment_id: int = Field(description="ID of the fragment the decision is based on, or 0 if not_covered")
    justification: str = Field(description="Short justification quoting or paraphrasing the fragment, in the question's language")


class _OwnKnowledgeSchema(BaseModel):
    agrees: bool = Field(description="true if the given answer is correct according to your knowledge")
    justification: str = Field(description="Short justification, in the question's language")


# --- 2. Output schemas (verifiedQuestions) ---
class VerifiedQuestion(ExtractedQuestion):
    verdict: Verdict
    checked_by: CheckName
    justification: str | None = None
    verification_source: str | None = None
    alternatives: list[str] | None = None


class VerificationOutput(BaseModel):
    questions: list[VerifiedQuestion]


@dataclass
class _Fragment:
    source: str
    page: int
    text: str


@dataclass
class _CheckOutcome:
    checked_by: CheckName
    verdict: Verdict
    answer: str | None
    justification: str | None = None
    source: str | None = None


# --- 3. Safe evaluation of arithmetic expressions (CheckDeterministic is done by code, not by the model) ---
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    name: getattr(math, name)
    for name in ("sqrt", "log", "log2", "log10", "exp", "sin", "cos", "tan", "ceil", "floor", "factorial", "comb", "perm")
} | {"abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float:
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            args = [_eval(a) for a in node.args]
            if node.func.id == "factorial" and args and args[0] > 1000:
                raise ValueError("Factorial argument too large")
            return _FUNCS[node.func.id](*args)
        raise ValueError(f"Unsupported element in expression: {ast.dump(node)[:60]}")

    value = _eval(ast.parse(expression.replace("^", "**"), mode="eval"))
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError("Result is not a finite real number")
    return float(value)


# --- 4. VERIFIER agent implementation ---
class VerifierAgent(Agent):
    """VERIFIER = (VerificationRequest . CHECK+ . ReturnVerified)ω;
    CHECK = [CheckDeterministic | CheckTrustedSource] . AssessAnswer (one CHECK per question)"""

    ONTOLOGY = "evilbots-study"
    ACTION = "verify-answers"
    FRAGMENT_MAX_CHARS = 1200
    FRAGMENTS_PER_QUESTION = 3

    CALCULATION_PROMPT = (
        "You are executing the CheckDeterministic activity of the VERIFIER role in an educational multi-agent system.\n"
        "Decide whether the question is a CALCULATION task: its answer is a number obtained by a computation. The "
        "question usually does NOT state the operation — derive it from domain knowledge (e.g. 'distance 50 m in 5 s, "
        "uniform motion, compute the speed' -> v = s / t -> '50 / 5'; 'how many bytes are in a terabyte' -> unit "
        "conversion). Use the values from the question and standard constants or conversion factors.\n"
        "Rules:\n"
        "1. Write the computation as a Python arithmetic expression containing at least one operation. Do NOT compute "
        "the result yourself and do NOT copy the given answer — the expression will be evaluated by code.\n"
        "2. Use the most direct reading of the question and do not assume details it does not state (e.g. an extra "
        "event at time 0). If another reading is also plausible (e.g. decimal vs binary units: 10**12 vs 2**40, or "
        "counting with/without the starting point), return one expression per interpretation, the direct one first.\n"
        "3. If the answer is a fact that is merely a number (a year, a version, a constant to remember, e.g. 'how many "
        "bits does an IPv4 address have'), or the question is conceptual, set is_calculation=false and expressions=[]."
    )

    TRUSTED_SOURCE_PROMPT = (
        "You are executing the CheckTrustedSource activity of the VERIFIER role in an educational multi-agent system.\n"
        "Compare the given answer with the attached fragments of lecture materials (trustedSources). Rules:\n"
        "1. Use ONLY the fragments, not your own knowledge.\n"
        "2. status='supported' if the fragments confirm the given answer.\n"
        "3. status='contradicted' if the fragments clearly show a different answer, or if the given answer is missing "
        "and the fragments contain it; put that answer into correct_answer (for closed questions copy one option "
        "verbatim).\n"
        "4. status='not_covered' if the fragments do not answer the question.\n"
        "5. LANGUAGE PRESERVATION: write the justification and the answer in the language of the question."
    )

    OWN_KNOWLEDGE_PROMPT = (
        "You are executing the AssessAnswer activity of the VERIFIER role in an educational multi-agent system.\n"
        "No calculation or lecture material applies to this question. Assess with your own knowledge whether the given "
        "answer is correct. You cannot change the answer, only agree or disagree. Write the justification in the "
        "language of the question."
    )

    _NUMBER_RE = re.compile(r"-?\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?")
    _OPTION_LABEL_RE = re.compile(r"^\s*([A-Za-z])\s*[).:]\s*")

    def __init__(self, jid: str, password: str):
        super().__init__(jid, password, verify_security=False)
        self.llm = get_llm_provider()

    # --- Permissions: reads supplied uniqueQuestions & trustedSources ---
    @staticmethod
    def _parse_request(body: str) -> tuple[list[UniqueQuestion], list[Path], Path]:
        """Body: JSON {'action', 'questions' | 'questions_path', 'trusted_sources'?, 'output_path'?}."""
        data = json.loads(body.strip())

        if isinstance(data.get("questions"), list):
            raw_questions = data["questions"]
        else:
            raw_path = data.get("questions_path") or data.get("input_path") or data.get("file_path")
            if not raw_path:
                raise ValueError("VerificationRequest must supply 'questions' or 'questions_path'.")
            input_path = Path(raw_path)
            if not input_path.exists():
                raise FileNotFoundError(f"Questions file not found: {input_path}")
            raw_questions = json.loads(input_path.read_text(encoding="utf-8")).get("questions", [])

        questions = [UniqueQuestion.model_validate(q) for q in raw_questions]
        if not questions:
            raise ValueError("Supplied uniqueQuestions list is empty.")

        trusted_paths = [Path(p) for p in data.get("trusted_sources") or []]
        missing = [str(p) for p in trusted_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Trusted source file(s) not found: {missing}")

        if data.get("output_path"):
            out_file = Path(data["output_path"])
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = Path("results") / f"verified_questions_{timestamp}.json"
        return questions, trusted_paths, out_file

    # --- trustedSources: split lecture materials into fragments and embed them ---
    @classmethod
    def _load_fragments(cls, trusted_paths: list[Path]) -> list[_Fragment]:
        fragments: list[_Fragment] = []
        for path in trusted_paths:
            with pymupdf.open(path) as doc:
                for page_num, page in enumerate(doc, start=1):
                    buffer = ""
                    for paragraph in re.split(r"\n\s*\n", page.get_text("text")):
                        paragraph = re.sub(r"\s+", " ", paragraph).strip()
                        if not paragraph:
                            continue
                        if buffer and len(buffer) + len(paragraph) > cls.FRAGMENT_MAX_CHARS:
                            fragments.append(_Fragment(path.name, page_num, buffer))
                            buffer = ""
                        buffer = f"{buffer} {paragraph}".strip()
                    if buffer:
                        fragments.append(_Fragment(path.name, page_num, buffer))
        return fragments

    @staticmethod
    def _normalize_rows(vectors: list[list[float]]) -> np.ndarray:
        matrix = np.asarray(vectors, dtype=float)
        if matrix.size == 0:
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1.0, norms)

    def _find_trusted_fragments(self, q_vector: np.ndarray | None, fragments: list[_Fragment], fragment_vectors: np.ndarray) -> list[_Fragment]:
        """Gateway 'Trusted source found': fragments with similarity >= TRUSTED_SOURCE_MIN_SIMILARITY."""
        if q_vector is None or not fragments:
            return []
        sims = fragment_vectors @ q_vector
        best = np.argsort(-sims)[: self.FRAGMENTS_PER_QUESTION]
        return [fragments[i] for i in best if sims[i] >= config.TRUSTED_SOURCE_MIN_SIMILARITY]

    # --- Answer helpers ---
    @classmethod
    def _resolve_answer(cls, q: ExtractedQuestion) -> str:
        """Returns the full option text for answers given as a letter (e.g. 'C' -> 'C) Dependencies')."""
        answer = (q.answer or "").strip()
        if q.options and answer:
            return cls._match_option(q.options, answer) or answer
        return answer

    @classmethod
    def _match_option(cls, options: list[str], answer: str) -> str | None:
        """Maps an answer (letter, full option or option text without label) to exactly one option."""
        def strip_label(text: str) -> str:
            return re.sub(r"\s+", " ", cls._OPTION_LABEL_RE.sub("", text)).strip().lower()

        answer = answer.strip()
        letter = re.fullmatch(r"([A-Za-z])\s*[).:]?", answer)
        for opt in options:
            label = cls._OPTION_LABEL_RE.match(opt)
            if opt.strip() == answer or (letter and label and label.group(1).lower() == letter.group(1).lower()):
                return opt.strip()
        matches = [o.strip() for o in options if strip_label(o) == strip_label(answer)]
        return matches[0] if len(matches) == 1 else None

    @classmethod
    def _extract_number(cls, text: str) -> tuple[float, int] | None:
        """First number in the text and its number of decimal places."""
        match = cls._NUMBER_RE.search(cls._OPTION_LABEL_RE.sub("", text or ""))
        if not match:
            return None
        raw = match.group(0).replace(" ", "").replace("\u00a0", "").replace(",", ".")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        return float(raw), decimals

    @staticmethod
    def _numbers_match(given: tuple[float, int], computed: float) -> bool:
        value, decimals = given
        if round(computed, decimals) == value:
            return True
        return abs(value - computed) <= 0.005 * max(1.0, abs(computed))

    @staticmethod
    def _format_number(value: float) -> str:
        return str(int(round(value))) if abs(value - round(value)) < 1e-9 else f"{value:.6g}"

    @classmethod
    def _looks_like_calculation(cls, q: ExtractedQuestion) -> bool:
        """Cheap pre-check before asking the model: the answer (or the options) is numeric.
        The question itself may contain no numbers (e.g. 'how many bytes are in a terabyte')."""
        candidates = [q.answer or ""] + (q.options or [])
        return any(cls._extract_number(c) for c in candidates)

    @staticmethod
    def _question_payload(q: ExtractedQuestion, answer: str) -> str:
        return json.dumps({"question": q.question, "options": q.options, "given_answer": answer}, ensure_ascii=False, indent=2)

    # --- Activity 1: CheckDeterministic (+ AssessAnswer decided by code) ---
    @staticmethod
    def _has_operation(expression: str) -> bool:
        """A bare number (e.g. '32') is a remembered fact, not a computation."""
        try:
            tree = ast.parse(expression.replace("^", "**"), mode="eval")
        except SyntaxError:
            return False
        return any(isinstance(node, (ast.BinOp, ast.Call)) for node in ast.walk(tree))

    async def _check_deterministic(self, q: ExtractedQuestion) -> _CheckOutcome | None:
        given_answer = self._resolve_answer(q)
        raw = await self.llm.generate(
            system_prompt=self.CALCULATION_PROMPT,
            user_prompt=self._question_payload(q, given_answer),
            response_schema=_CalculationSchema,
        )
        calc = _CalculationSchema.model_validate_json(raw)
        if not calc.is_calculation:
            return None

        # Evaluate every interpretation by code; skip expressions without an operation or that fail
        computed: list[tuple[str, float]] = []
        for expression in dict.fromkeys(e.strip() for e in calc.expressions if e.strip()):
            if not self._has_operation(expression):
                print(f"[VERIFIER]   q{q.id}: expression '{expression}' has no operation - ignored.")
                continue
            try:
                computed.append((expression, safe_eval(expression)))
            except Exception as e:
                print(f"[VERIFIER]   q{q.id}: expression '{expression}' could not be evaluated ({e}).")
        if not computed:
            return None

        results = "; ".join(f"{expr} = {self._format_number(value)}" for expr, value in computed)
        source = f"CheckDeterministic: {results}"
        given = self._extract_number(given_answer)

        # Given answer matches any valid interpretation -> correct
        for expression, value in computed:
            if given is not None and self._numbers_match(given, value):
                return _CheckOutcome(
                    "CheckDeterministic",
                    "correct",
                    q.answer,
                    f"Computed result {self._format_number(value)} matches the given answer.",
                    f"CheckDeterministic: {expression} = {self._format_number(value)}",
                )

        # Interpretations disagree -> the answer cannot be changed with certainty
        values = [value for _, value in computed]
        if any(not self._numbers_match((v, 12), values[0]) for v in values[1:]):
            return _CheckOutcome(
                "CheckDeterministic",
                "unconfirmed",
                q.answer,
                f"Given answer '{given_answer or '-'}' matches none of the possible interpretations ({results}); answer left unchanged.",
                source,
            )

        computed_value = values[0]
        computed_str = self._format_number(computed_value)
        if q.options:
            matching = [o for o in q.options if (n := self._extract_number(o)) and self._numbers_match(n, computed_value)]
            if len(matching) != 1:
                return _CheckOutcome(
                    "CheckDeterministic",
                    "unconfirmed",
                    q.answer,
                    f"Computed result {computed_str} does not match exactly one option; answer left unchanged.",
                    source,
                )
            new_answer = matching[0].strip()
        else:
            new_answer = f"{computed_str} {calc.unit}".strip()

        return _CheckOutcome(
            "CheckDeterministic",
            "corrected",
            new_answer,
            f"Given answer '{given_answer or '-'}' differs from the computed result {computed_str}.",
            source,
        )

    # --- Activity 2: CheckTrustedSource (+ AssessAnswer from its result) ---
    async def _check_trusted_source(self, q: ExtractedQuestion, fragments: list[_Fragment]) -> _CheckOutcome | None:
        given_answer = self._resolve_answer(q)
        fragments_text = "\n\n".join(f"[{i}] ({f.source}, p. {f.page}): {f.text}" for i, f in enumerate(fragments, start=1))
        raw = await self.llm.generate(
            system_prompt=self.TRUSTED_SOURCE_PROMPT,
            user_prompt=f"Question:\n{self._question_payload(q, given_answer)}\n\nFragments of trustedSources:\n{fragments_text}",
            response_schema=_TrustedCheckSchema,
        )
        check = _TrustedCheckSchema.model_validate_json(raw)
        status = check.status.strip().lower()
        if status not in ("supported", "contradicted"):
            return None

        fragment = fragments[check.fragment_id - 1] if 1 <= check.fragment_id <= len(fragments) else fragments[0]
        source = f"CheckTrustedSource: {fragment.source}, p. {fragment.page}"
        justification = check.justification.strip() or None

        if status == "supported" and q.answer:
            return _CheckOutcome("CheckTrustedSource", "correct", q.answer, justification, source)

        new_answer = check.correct_answer.strip()
        if q.options:
            new_answer = self._match_option(q.options, new_answer) or ""
        if not new_answer:
            return _CheckOutcome("CheckTrustedSource", "unconfirmed", q.answer, justification, source)
        return _CheckOutcome("CheckTrustedSource", "corrected", new_answer, justification, source)

    # --- Activity 3: AssessAnswer without any applicable check (can at most mark as unconfirmed) ---
    async def _assess_without_check(self, q: ExtractedQuestion, use_model: bool) -> _CheckOutcome:
        if not q.answer:
            return _CheckOutcome("None", "unconfirmed", None, "No answer in the materials and no check was applicable.")
        if not use_model:
            return _CheckOutcome("None", "unconfirmed", q.answer, "No check was applicable.")

        raw = await self.llm.generate(
            system_prompt=self.OWN_KNOWLEDGE_PROMPT,
            user_prompt=self._question_payload(q, self._resolve_answer(q)),
            response_schema=_OwnKnowledgeSchema,
        )
        assessment = _OwnKnowledgeSchema.model_validate_json(raw)
        verdict: Verdict = "correct" if assessment.agrees else "unconfirmed"
        return _CheckOutcome("None", verdict, q.answer, assessment.justification.strip() or None)

    # --- CHECK = [CheckDeterministic | CheckTrustedSource] . AssessAnswer ---
    async def _check_question(
        self,
        q: ExtractedQuestion,
        q_vector: np.ndarray | None,
        fragments: list[_Fragment],
        fragment_vectors: np.ndarray,
        use_model_assessment: bool = True,
    ) -> _CheckOutcome:
        if self._looks_like_calculation(q):
            outcome = await self._check_deterministic(q)
            if outcome is not None:
                return outcome

        found = self._find_trusted_fragments(q_vector, fragments, fragment_vectors)
        if found:
            outcome = await self._check_trusted_source(q, found)
            if outcome is not None:
                return outcome

        return await self._assess_without_check(q, use_model_assessment)

    @staticmethod
    def _to_verified(q: UniqueQuestion, outcome: _CheckOutcome, **overrides: Any) -> VerifiedQuestion:
        data = q.model_dump(exclude={"conflict_with"})
        data.update(
            answer=outcome.answer,
            verdict=outcome.verdict,
            checked_by=outcome.checked_by,
            justification=outcome.justification,
            verification_source=outcome.source,
        )
        data.update(overrides)
        return VerifiedQuestion(**data)

    # --- Conflicts marked by DEDUPLICATOR: keep exactly one question per conflict group ---
    def _resolve_conflict(self, members: list[UniqueQuestion], outcomes: list[_CheckOutcome]) -> VerifiedQuestion:
        frequency = sum(q.frequency for q in members)
        known_points = [q.points for q in members if q.points]
        points = max(known_points) if known_points else None
        ids = ", ".join(str(q.id) for q in members)
        merged_fields = {"frequency": frequency, "points": points, "weight": points if points is not None else 1.0}

        # 1st choice: answer confirmed by a check; 2nd choice: answer corrected by a check
        for wanted in ("correct", "corrected"):
            for q, outcome in zip(members, outcomes):
                if outcome.checked_by != "None" and outcome.verdict == wanted:
                    note = f"Conflict between questions [{ids}] resolved by {outcome.checked_by}."
                    return self._to_verified(
                        q, outcome, justification=f"{note} {outcome.justification or ''}".strip(), **merged_fields
                    )

        # No check applied: keep one question as unconfirmed with all answers in 'alternatives'
        alternatives = list(dict.fromkeys(self._resolve_answer(q) for q in members if q.answer))
        keep = members[0]
        return self._to_verified(
            keep,
            _CheckOutcome("None", "unconfirmed", keep.answer),
            justification=f"Conflicting answers in questions [{ids}]; no check could confirm any of them.",
            alternatives=alternatives,
            **merged_fields,
        )

    @staticmethod
    def _conflict_units(questions: list[UniqueQuestion]) -> list[list[UniqueQuestion]]:
        """Splits questions into single questions and conflict groups (connected through 'conflict_with')."""
        by_id = {q.id: q for q in questions}
        seen: set[int] = set()
        units: list[list[UniqueQuestion]] = []
        for q in questions:
            if q.id in seen:
                continue
            stack, unit = [q.id], []
            while stack:
                qid = stack.pop()
                if qid in seen or qid not in by_id:
                    continue
                seen.add(qid)
                unit.append(by_id[qid])
                stack.extend(by_id[qid].conflict_with or [])
            units.append(sorted(unit, key=lambda x: x.id))
        return units

    # --- Safety invariant verification ---
    @staticmethod
    def _assert_safety_invariants(units: list[list[UniqueQuestion]], verified: list[VerifiedQuestion]) -> None:
        verified_ids = {v.id for v in verified}
        for v in verified:
            # ∀q: answerChanged(q) ⇒ checkedBy(q) ∈ {CheckDeterministic, CheckTrustedSource} ∧ justification ∧ source
            if v.verdict == "corrected" and (
                v.checked_by == "None" or not v.justification or not v.verification_source
            ):
                raise RuntimeError(f"Safety violation: answer of q={v.id} changed without a check, justification or source.")
        for unit in units:
            # conflict(q1, q2) ⇒ |{q1, q2} ∩ verifiedQuestions| = 1
            if len({q.id for q in unit} & verified_ids) != 1:
                raise RuntimeError(f"Safety violation: conflict group {[q.id for q in unit]} not reduced to one question.")

    # --- FIPA-Request helpers ---
    @classmethod
    def _reply(cls, msg: Message, performative: str, content: dict[str, Any]) -> Message:
        reply = msg.make_reply()
        reply.set_metadata("performative", performative)
        reply.set_metadata("protocol", "ReturnVerified")
        reply.set_metadata("language", "JSON")
        reply.set_metadata("ontology", cls.ONTOLOGY)
        reply.set_metadata("in-reply-to", msg.get_metadata("reply-with") or "")
        reply.body = json.dumps({"action": cls.ACTION, **content}, ensure_ascii=False)
        return reply

    class VerifyBehaviour(CyclicBehaviour):
        async def run(self):
            # 1. VerificationRequest
            msg = await self.receive(timeout=10)
            if not msg:
                return

            agent = self.agent
            try:
                questions, trusted_paths, out_file = agent._parse_request(msg.body)
            except Exception as e:
                print(f"[VERIFIER] Refusing VerificationRequest from {msg.sender}: {e}")
                await self.send(agent._reply(msg, "refuse", {"reason": "invalid-request", "details": str(e)}))
                return

            print(
                f"[VERIFIER] [VerificationRequest] Received {len(questions)} question(s) and "
                f"{len(trusted_paths)} trusted source(s) from {msg.sender}"
            )
            await self.send(agent._reply(msg, "agree", {}))

            try:
                # trustedSources: fragments + embeddings (computed once per request)
                fragments = agent._load_fragments(trusted_paths)
                fragment_vectors = agent._normalize_rows(await agent.llm.embed([f.text for f in fragments])) if fragments else np.empty((0, 0))
                q_vectors: dict[int, np.ndarray] = {}
                if fragments:
                    texts = [q.question + ("\n" + "\n".join(q.options) if q.options else "") for q in questions]
                    rows = agent._normalize_rows(await agent.llm.embed(texts))
                    q_vectors = {q.id: rows[i] for i, q in enumerate(questions)}
                    print(f"[VERIFIER] Loaded {len(fragments)} fragment(s) from trustedSources.")
                elif trusted_paths:
                    print("[VERIFIER] Warning: trustedSources contain no selectable text; CheckTrustedSource will not apply.")

                # 2. CHECK+ (one CHECK per question, conflicts resolved per group)
                units = agent._conflict_units(questions)
                verified: list[VerifiedQuestion] = []
                for u_idx, unit in enumerate(units, start=1):
                    is_conflict = len(unit) > 1
                    outcomes = []
                    for q in unit:
                        outcome = await agent._check_question(
                            q, q_vectors.get(q.id), fragments, fragment_vectors, use_model_assessment=not is_conflict
                        )
                        outcomes.append(outcome)
                        print(f"[VERIFIER] [{u_idx}/{len(units)}] q{q.id}: {outcome.checked_by} -> {outcome.verdict}")

                    if is_conflict:
                        kept = agent._resolve_conflict(unit, outcomes)
                        print(f"[VERIFIER]   Conflict {[q.id for q in unit]} resolved: kept q{kept.id} ({kept.verdict}).")
                        verified.append(kept)
                    else:
                        verified.append(agent._to_verified(unit[0], outcomes[0]))

                agent._assert_safety_invariants(units, verified)
                verified.sort(key=lambda v: v.id)

                output = VerificationOutput(questions=verified)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(output.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")

                # 3. ReturnVerified
                verdicts = {v: sum(1 for q in verified if q.verdict == v) for v in ("correct", "corrected", "unconfirmed")}
                reply = agent._reply(msg, "inform", {"file_path": str(out_file), "count": len(verified), "verdicts": verdicts})
                print(f"[VERIFIER] [ReturnVerified] {len(verified)} question(s) verified {verdicts}. Saved to {out_file}.")
            except Exception as e:
                print(f"[VERIFIER] Error during verification: {e}")
                reply = agent._reply(msg, "failure", {"reason": "verification-error", "details": str(e)})

            await self.send(reply)

    async def setup(self):
        print(f"[VERIFIER] Ready to work ({self.jid})")
        template = Template()
        template.set_metadata("protocol", "VerificationRequest")
        self.add_behaviour(self.VerifyBehaviour(), template)
