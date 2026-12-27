import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message
from spade.template import Template

from agents.extractor import ExtractedQuestion
from agents.llm_provider import get_llm_provider
from config import config


# --- 1. Deduplicator-specific output schemas (uniqueQuestions & mergeLog) ---
class UniqueQuestion(ExtractedQuestion):
    # 'frequency' (inherited) holds occurrenceCount: |{q : represents(u, q)}|
    conflict_with: list[int] | None = None  # IDs of questions with the same meaning but a different answer


class MergedQuestion(BaseModel):
    id: int
    similarity: float
    source_file: str


class MergeLogEntry(BaseModel):
    representative_id: int
    merged: list[MergedQuestion]


class DeduplicationOutput(BaseModel):
    questions: list[UniqueQuestion]
    mergeLog: list[MergeLogEntry]
    conflicts: list[list[int]]


# --- 2. Deduplicator agent implementation ---
class DeduplicatorAgent(Agent):
    """DEDUPLICATOR = (DeduplicationRequest . NormalizeText . FindSemanticDuplicates . MergeDuplicates . ReturnDeduplicated)ω"""

    ONTOLOGY = "evilbots-study"
    ACTION = "deduplicate"

    _POINTS_RE = re.compile(r"[\(\[]\s*\d+(?:[.,]\d+)?\s*(?:pkt|pts|points?|p)\.?\s*[\)\]]", re.IGNORECASE)
    _NUMBERING_RE = re.compile(
        r"^\s*(?:(?:pyt(?:anie)?|zad(?:anie)?|question|task)\.?\s*\d+\s*[.):\]-]?|\d+\s*[.):\]](?!\d))\s*",
        re.IGNORECASE,
    )
    _OPTION_LABEL_RE = re.compile(r"^\s*([A-Za-z])\s*[).:]\s*")

    def __init__(self, jid: str, password: str, threshold: float | None = None):
        super().__init__(jid, password, verify_security=False)
        self.llm = get_llm_provider()
        self.threshold = threshold if threshold is not None else config.DEDUP_SIMILARITY_THRESHOLD

    # --- Permissions: reads supplied questions ---
    @staticmethod
    def _parse_request(body: str) -> tuple[list[ExtractedQuestion], Path]:
        """Body: JSON {'action', 'questions' | 'questions_path', 'output_path'?}."""
        data = json.loads(body.strip())

        if isinstance(data.get("questions"), list):
            raw_questions = data["questions"]
        else:
            raw_path = data.get("questions_path") or data.get("input_path") or data.get("file_path")
            if not raw_path:
                raise ValueError("DeduplicationRequest must supply 'questions' or 'questions_path'.")
            input_path = Path(raw_path)
            if not input_path.exists():
                raise FileNotFoundError(f"Questions file not found: {input_path}")
            raw_questions = json.loads(input_path.read_text(encoding="utf-8")).get("questions", [])

        questions = [ExtractedQuestion.model_validate(q) for q in raw_questions]
        if not questions:
            raise ValueError("Supplied questions list is empty.")

        if data.get("output_path"):
            out_file = Path(data["output_path"])
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = Path("results") / f"unique_questions_{timestamp}.json"
        return questions, out_file

    # --- Activity 1: NormalizeText ---
    @classmethod
    def _normalize_text(cls, text: str) -> str:
        text = unicodedata.normalize("NFKC", text or "")
        text = cls._POINTS_RE.sub(" ", text)
        text = cls._NUMBERING_RE.sub("", text, count=1)
        return re.sub(r"\s+", " ", text).strip().lower()

    @classmethod
    def _embedding_text(cls, q: ExtractedQuestion) -> str:
        """Question text + options (without labels, sorted, so the order of options does not matter)."""
        text = cls._normalize_text(q.question)
        if q.options:
            options = sorted(cls._normalize_text(cls._OPTION_LABEL_RE.sub("", o)) for o in q.options)
            text += "\n" + "; ".join(options)
        return text

    @classmethod
    def _answer_key(cls, q: ExtractedQuestion) -> str:
        """Normalized answer used by sameAnswer(q1, q2); option letters are resolved to option text."""
        answer = (q.answer or "").strip()
        if not answer:
            return ""
        if q.options:
            letter = re.fullmatch(r"([A-Za-z])\s*[).:]?", answer)
            if letter:
                for opt in q.options:
                    label = cls._OPTION_LABEL_RE.match(opt)
                    if label and label.group(1).lower() == letter.group(1).lower():
                        answer = opt
                        break
        # Trailing punctuation is ignored ('... odbiorcę.' == '... odbiorcę'), e.g. after OCR of a screenshot
        return cls._normalize_text(cls._OPTION_LABEL_RE.sub("", answer)).rstrip(" .;,:!")

    # --- Activity 2: FindSemanticDuplicates ---
    async def _find_semantic_duplicates(self, questions: list[ExtractedQuestion]) -> list[list[tuple[int, float]]]:
        """Groups questions with sameMeaning(q1, q2) <=> cos(emb(q1), emb(q2)) >= θ.

        Leader clustering: a question joins the most similar existing group whose first question (leader)
        has similarity >= θ, otherwise it starts a new group. Returns lists of (question index, similarity to leader).
        """
        vectors = np.asarray(await self.llm.embed([self._embedding_text(q) for q in questions]), dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.where(norms == 0, 1.0, norms)

        groups: list[list[tuple[int, float]]] = []
        leaders: list[int] = []
        for idx in range(len(questions)):
            if leaders:
                sims = vectors[leaders] @ vectors[idx]
                best = int(np.argmax(sims))
                if sims[best] >= self.threshold:
                    groups[best].append((idx, round(float(sims[best]), 4)))
                    continue
            leaders.append(idx)
            groups.append([(idx, 1.0)])
        return groups

    # --- Activity 3: MergeDuplicates ---
    @classmethod
    def _merge_duplicates(
        cls,
        questions: list[ExtractedQuestion],
        meaning_groups: list[list[tuple[int, float]]],
    ) -> tuple[list[UniqueQuestion], list[MergeLogEntry], list[list[int]]]:
        unique: list[UniqueQuestion] = []
        merge_log: list[MergeLogEntry] = []
        conflicts: list[list[int]] = []

        for group in meaning_groups:
            # Split one meaning group by answer: same answer -> merge, different answer -> conflict
            answer_groups: list[dict[str, Any]] = []
            for idx, sim in group:
                key = cls._answer_key(questions[idx])
                target = next((g for g in answer_groups if not key or not g["key"] or g["key"] == key), None)
                if target is None:
                    answer_groups.append({"key": key, "members": [(idx, sim)]})
                else:
                    target["members"].append((idx, sim))
                    target["key"] = target["key"] or key

            group_reps: list[UniqueQuestion] = []
            for ag in answer_groups:
                members = [questions[i] for i, _ in ag["members"]]
                rep_source = next((q for q in members if q.answer), members[0])  # prefer a question with an answer
                known_points = [q.points for q in members if q.points]
                points = max(known_points) if known_points else None

                rep = UniqueQuestion(
                    **rep_source.model_dump(exclude={"points", "weight", "frequency"}),
                    points=points,
                    weight=points if points is not None else 1.0,
                    frequency=sum(q.frequency for q in members),
                )
                group_reps.append(rep)

                merged = [
                    MergedQuestion(id=questions[i].id, similarity=sim, source_file=questions[i].source_file)
                    for i, sim in ag["members"]
                    if questions[i].id != rep.id
                ]
                if merged:
                    merge_log.append(MergeLogEntry(representative_id=rep.id, merged=merged))

            if len(group_reps) > 1:
                ids = [r.id for r in group_reps]
                for rep in group_reps:
                    rep.conflict_with = [i for i in ids if i != rep.id]
                conflicts.append(ids)
            unique.extend(group_reps)

        unique.sort(key=lambda q: q.id)
        return unique, merge_log, conflicts

    # --- Safety invariant verification ---
    @staticmethod
    def _assert_safety_invariants(
        questions: list[ExtractedQuestion],
        unique: list[UniqueQuestion],
        merge_log: list[MergeLogEntry],
    ) -> None:
        # ∀q ∈ questions: ∃u ∈ uniqueQuestions: represents(u, q)
        represented = {u.id for u in unique} | {m.id for e in merge_log for m in e.merged}
        missing = [q.id for q in questions if q.id not in represented]
        if missing:
            raise RuntimeError(f"Safety violation: questions without representative: {missing}")

        # ∀u ∈ uniqueQuestions: occurrenceCount(u) = |{q : represents(u, q)}|
        input_freq = {q.id: q.frequency for q in questions}
        merged_by_rep = {e.representative_id: e.merged for e in merge_log}
        for u in unique:
            expected = input_freq[u.id] + sum(input_freq[m.id] for m in merged_by_rep.get(u.id, []))
            if u.frequency != expected:
                raise RuntimeError(f"Safety violation: occurrenceCount(u={u.id}) = {u.frequency} (expected {expected}).")

    # --- FIPA-Request helpers ---
    @classmethod
    def _reply(cls, msg: Message, performative: str, content: dict[str, Any]) -> Message:
        reply = msg.make_reply()
        reply.set_metadata("performative", performative)
        reply.set_metadata("protocol", "ReturnDeduplicated")
        reply.set_metadata("language", "JSON")
        reply.set_metadata("ontology", cls.ONTOLOGY)
        reply.set_metadata("in-reply-to", msg.get_metadata("reply-with") or "")
        reply.body = json.dumps({"action": cls.ACTION, **content}, ensure_ascii=False)
        return reply

    class DeduplicateBehaviour(CyclicBehaviour):
        async def run(self):
            # 1. DeduplicationRequest
            msg = await self.receive(timeout=10)
            if not msg:
                return

            agent = self.agent
            try:
                questions, out_file = agent._parse_request(msg.body)
            except Exception as e:
                print(f"[DEDUPLICATOR] Refusing DeduplicationRequest from {msg.sender}: {e}")
                await self.send(agent._reply(msg, "refuse", {"reason": "invalid-request", "details": str(e)}))
                return

            print(f"[DEDUPLICATOR] [DeduplicationRequest] Received {len(questions)} question(s) from {msg.sender}")
            await self.send(agent._reply(msg, "agree", {}))

            try:
                # 2. NormalizeText + 3. FindSemanticDuplicates
                print(f"[DEDUPLICATOR] [NormalizeText] [FindSemanticDuplicates] Comparing embeddings (θ = {agent.threshold})...")
                meaning_groups = await agent._find_semantic_duplicates(questions)

                # 4. MergeDuplicates
                print(f"[DEDUPLICATOR] [MergeDuplicates] {len(meaning_groups)} distinct meaning(s) found. Merging...")
                unique, merge_log, conflicts = agent._merge_duplicates(questions, meaning_groups)
                agent._assert_safety_invariants(questions, unique, merge_log)

                output = DeduplicationOutput(questions=unique, mergeLog=merge_log, conflicts=conflicts)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(output.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")

                # 5. ReturnDeduplicated
                merged_count = sum(len(e.merged) for e in merge_log)
                reply = agent._reply(
                    msg,
                    "inform",
                    {"file_path": str(out_file), "count": len(unique), "merged": merged_count, "conflicts": len(conflicts)},
                )
                print(
                    f"[DEDUPLICATOR] [ReturnDeduplicated] {len(questions)} -> {len(unique)} question(s) "
                    f"({merged_count} merged, {len(conflicts)} conflict group(s)). Saved to {out_file}."
                )
            except Exception as e:
                print(f"[DEDUPLICATOR] Error during deduplication: {e}")
                reply = agent._reply(msg, "failure", {"reason": "deduplication-error", "details": str(e)})

            await self.send(reply)

    async def setup(self):
        print(f"[DEDUPLICATOR] Ready to work ({self.jid})")
        template = Template()
        template.set_metadata("protocol", "DeduplicationRequest")
        self.add_behaviour(self.DeduplicateBehaviour(), template)
