import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.template import Template

from agents.llm_provider import get_llm_provider

TaskType = Literal["flashcard", "closed", "open", "calculation"]
ALLOWED_FORMATS: set[str] = {"flashcard", "closed", "open", "calculation"}
DEFAULT_TASK_TYPES: list[str] = ["flashcard", "closed", "open", "calculation"]


# --- Question creator-specific output schemas ---
class _RawTaskSchema(BaseModel):
    task_type: str = Field(description="One of: 'closed', 'open', 'calculation'")
    question: str = Field(description="Task text, in the same language as the source questions")
    options: list[str] = Field(description="4 answer choices ('A) ...') for closed tasks; empty list [] otherwise")
    correct_answer: str = Field(description="Correct answer: exactly one of the options for closed tasks, model answer otherwise")
    explanation: str = Field(description="Short explanation of why the answer is correct, or '' if none")
    source_question_ids: list[int] = Field(description="IDs of the source questions this task was derived from")


class _RawTasksSchema(BaseModel):
    tasks: list[_RawTaskSchema]


class GeneratedTask(BaseModel):
    id: int
    task_type: TaskType
    topic: str
    question: str
    options: list[str] | None = None
    correct_answer: str
    explanation: str | None = None
    source_question_ids: list[int]
    weight: float = 1.0


class CreationOutput(BaseModel):
    tasks: list[GeneratedTask]


# --- Question creator agent implementation ---
class QuestionCreatorAgent(Agent):
    GENERATION_PROMPT = (
        "You are the QUESTION_CREATOR module in an educational multi-agent system. "
        "You receive verified questions (with correct answers) belonging to ONE topic and must create new study tasks.\n\n"
        "Rules:\n"
        "1. Use ONLY facts contained in the provided questions and their answers. Never add new knowledge.\n"
        "2. Allowed task types: {task_types}. Generate only these types.\n"
        "3. 'closed': exactly 4 options labelled 'A) ...', 'B) ...', 'C) ...', 'D) ...'. Exactly ONE option is correct and "
        "'correct_answer' must be copied verbatim from 'options'. Distractors must be plausible, but definitely wrong.\n"
        "4. 'open': an open question requiring a short written answer; 'correct_answer' is a concise model answer.\n"
        "5. 'calculation': ONLY if the source question contains a calculation. Create a variant with different numbers "
        "and give the full, correct result with the solution steps in 'explanation'.\n"
        "6. In 'source_question_ids' list the IDs of ALL questions the task is based on (at least one, only IDs that were provided).\n"
        "7. LANGUAGE PRESERVATION: write tasks in the same language as the source questions. Do NOT translate.\n"
        "8. Do not duplicate tasks. Create at most {max_tasks} tasks for this topic."
    )

    def __init__(self, jid: str, password: str):
        super().__init__(jid, password, verify_security=False)
        self.llm = get_llm_provider()

    @staticmethod
    def _parse_request(body: str) -> tuple[str, Path, dict[str, Any]]:
        """Body: JSON {'input_path', 'output_path'?, 'preferences'?}."""
        data = json.loads(body.strip())
        input_path: str = data["input_path"]
        preferences: dict[str, Any] = data.get("preferences") or {}

        if data.get("output_path"):
            out_file = Path(data["output_path"])
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = Path("results") / f"tasks_{timestamp}.json"
        return input_path, out_file, preferences
    
    @staticmethod
    def _load_groups(input_path: str) -> list[dict[str, Any]]:
        """Loads topic groups produced by ANALYST in the canonical 'topicGroups' format."""
        data = json.loads(Path(input_path).read_text(encoding="utf-8"))

        if "topicGroups" not in data or not isinstance(data["topicGroups"], list):
            raise ValueError(
                f"Expected 'topicGroups' list in ANALYST output ({input_path})."
            )

        groups = [
            {"topic": g["topic_label"], "questions": g["questions"]}
            for g in data["topicGroups"]
        ]

        topic_order = data.get("topicOrder")
        if topic_order:
            rank = {label: i for i, label in enumerate(topic_order)}
            groups.sort(key=lambda g: rank.get(g["topic"], len(rank)))

        return groups

    @staticmethod
    def _resolve_answer_with_options(answer: str, options: list[str] | None) -> str:
        answer = answer.strip()
        if not options:
            return answer

        prefix = f"{answer.upper()}) "
        for opt in options:
            opt_clean = opt.strip()
            if opt_clean.upper().startswith(prefix) or opt_clean.upper() == answer.upper():
                return opt_clean
        return answer

    @classmethod
    def _make_flashcards(cls, topic: str, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cards = []
        for q in questions:
            raw_answer = q.get("answer")
            if not raw_answer:
                continue

            options = q.get("options") or None
            resolved_answer = cls._resolve_answer_with_options(str(raw_answer), options)

            cards.append(
                {
                    "task_type": "flashcard",
                    "topic": topic,
                    "question": q["question"],
                    "options": options,
                    "correct_answer": resolved_answer,
                    "explanation": None,
                    "source_question_ids": [q["id"]],
                    "weight": float(q.get("weight", q.get("points", 1.0))),
                }
            )
        return cards

    async def _make_llm_tasks(
        self, topic: str, questions: list[dict[str, Any]], task_types: list[str], max_tasks: int
    ) -> list[dict[str, Any]]:
        llm_types = [t for t in task_types if t != "flashcard"]
        if not llm_types or not questions:
            return []

        payload = [
            {"id": q["id"], "question": q["question"], "options": q.get("options"), "answer": q.get("answer")}
            for q in questions
        ]
        raw_json = await self.llm.generate(
            system_prompt=self.GENERATION_PROMPT.format(task_types=", ".join(llm_types), max_tasks=max_tasks),
            user_prompt=f"Topic: {topic}\nVerified questions:\n{json.dumps(payload, ensure_ascii=False, indent=2)}",
            response_schema=_RawTasksSchema,
        )
        raw = _RawTasksSchema.model_validate_json(raw_json)

        weights = {q["id"]: float(q.get("weight", 1.0)) for q in questions}
        valid: list[dict[str, Any]] = []
        for t in raw.tasks[:max_tasks]:
            ttype = t.task_type.strip().lower()
            sources = [i for i in t.source_question_ids if i in weights]

            if ttype not in ALLOWED_FORMATS or ttype not in llm_types or not sources:
                continue
            if not t.question.strip() or not t.correct_answer.strip():
                continue
            if ttype == "closed" and (len(t.options) != 4 or t.correct_answer.strip() not in [o.strip() for o in t.options]):
                continue

            valid.append(
                {
                    "task_type": ttype,
                    "topic": topic,
                    "question": t.question.strip(),
                    "options": t.options if ttype == "closed" else None,
                    "correct_answer": t.correct_answer.strip(),
                    "explanation": t.explanation.strip() or None,
                    "source_question_ids": sources,
                    "weight": max(weights[i] for i in sources),
                }
            )
        return valid

    class CreateBehaviour(CyclicBehaviour):
        async def run(self):
            msg = await self.receive(timeout=10)
            if not msg:
                return

            reply = msg.make_reply()
            reply.set_metadata("protocol", "ReturnTasks")
            reply.set_metadata("language", "Format .json")

            try:
                input_path, out_file, prefs = self.agent._parse_request(msg.body)
                print(f"[QUESTION_CREATOR] Received CreationRequest from {msg.sender} for file: {input_path}")

                task_types = [t for t in prefs.get("task_types", DEFAULT_TASK_TYPES) if t in ALLOWED_FORMATS]
                max_tasks = int(prefs.get("max_tasks_per_topic", 10))
                groups = self.agent._load_groups(input_path)

                all_tasks: list[dict[str, Any]] = []
                for g_idx, group in enumerate(groups, start=1):
                    topic, questions = group["topic"], group["questions"]
                    print(f"[QUESTION_CREATOR] [{g_idx}/{len(groups)}] Generating tasks for topic: {topic} ({len(questions)} q.)")

                    group_tasks: list[dict[str, Any]] = []
                    if "flashcard" in task_types:
                        group_tasks.extend(self.agent._make_flashcards(topic, questions))
                    group_tasks.extend(await self.agent._make_llm_tasks(topic, questions, task_types, max_tasks))

                    group_tasks.sort(key=lambda t: -t["weight"])
                    all_tasks.extend(group_tasks)

                tasks = [GeneratedTask(id=i, **t) for i, t in enumerate(all_tasks, start=1)]
                output = CreationOutput(tasks=tasks)

                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(output.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")

                reply.set_metadata("performative", "agree")
                reply.body = json.dumps({"file_path": str(out_file), "count": len(tasks)}, ensure_ascii=False)
                print(f"[QUESTION_CREATOR] Saved {len(tasks)} task(s) to {out_file}. Sending file path.")
            except Exception as e:
                print(f"[QUESTION_CREATOR] Error during task creation: {e}")
                reply.set_metadata("performative", "failure")
                reply.body = json.dumps({"error": str(e)}, ensure_ascii=False)

            await self.send(reply)

    async def setup(self):
        print(f"[QUESTION_CREATOR] Ready to work ({self.jid})")
        template = Template()
        template.set_metadata("protocol", "CreationRequest")
        self.add_behaviour(self.CreateBehaviour(), template)