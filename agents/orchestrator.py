import asyncio
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from spade.agent import Agent
from spade.behaviour import OneShotBehaviour
from spade.message import Message

from config import config

DEFAULT_PREFERENCES: dict[str, Any] = {
    # VERIFIER (preferences.verifyAnswers, default: true)
    "verify_answers": True,
    # ANALYST
    "order_topics": True,
    "ordering_criteria": "from foundational concepts to advanced mechanisms",
    # QUESTION_CREATOR
    "task_types": ["flashcard", "closed", "open", "calculation"],
    "max_tasks_per_topic": 10,
}


class OrchestratorAgent(Agent):
    def __init__(
        self,
        jid: str,
        password: str,
        pdf_paths: list[str],
        output_json_path: str,
        preferences: dict[str, Any] | None = None,
        trusted_paths: list[str] | None = None,
    ):
        super().__init__(jid, password, verify_security=False)
        self.pdf_paths = pdf_paths
        self.trusted_paths: list[str] = trusted_paths or []
        self.job_id = uuid.uuid4().hex[:12]  # FIPA :conversation-id of this job
        self.output_json_path = output_json_path
        self.preferences: dict[str, Any] = {**DEFAULT_PREFERENCES, **(preferences or {})}
        self.pipeline_state: dict[str, Any] = {
            "stage": "INIT",
            "processed_files": [],
        }
        self.extracted_file_path: str | None = None
        self.unique_file_path: str | None = None
        self.verified_file_path: str | None = None
        self.grouped_file_path: str | None = None
        self.tasks_file_path: str | None = None

    class PipelineBehaviour(OneShotBehaviour):
        async def run(self):
            self.agent.pipeline_state["stage"] = "PLANNING"
            print(f"[ORCHESTRATOR] PlanPipeline: Prepared {len(self.agent.pdf_paths)} PDF file(s) for extraction.")

            extract_result = await self.run_extract_stage()
            if not extract_result:
                print("[ORCHESTRATOR] Error: Failed to obtain data from the Extractor.")
                await self.agent.stop()
                return

            if extract_result.get("count", 0) == 0:
                print("[ORCHESTRATOR] Warning: Extractor returned 0 questions. Stopping pipeline.")
                await self.agent.stop()
                return

            self.agent.extracted_file_path = extract_result["file_path"]
            self.agent.pipeline_state["processed_files"] = self.agent.pdf_paths
            self.agent.pipeline_state["extracted_count"] = extract_result["count"]
            self.agent.pipeline_state["stage"] = "EXTRACTED_SAVED"

            print(f"[ORCHESTRATOR] Extraction complete ({extract_result['count']} questions). " f"File ready at: {self.agent.extracted_file_path}")

            extracted_path = Path(self.agent.extracted_file_path)

            # --- Deduplication (DEDUPLICATOR) ---
            dedup_result = await self.run_dedup_stage(
                questions_path=str(extracted_path),
                question_count=extract_result["count"],
                output_path=str(extracted_path.with_name(f"unique_{extracted_path.name}")),
            )
            if not dedup_result:
                print("[ORCHESTRATOR] Error: Failed to obtain uniqueQuestions from the Deduplicator.")
                await self.agent.stop()
                return

            self.agent.unique_file_path = dedup_result["file_path"]
            self.agent.pipeline_state["unique_count"] = dedup_result["count"]
            self.agent.pipeline_state["stage"] = "DEDUPLICATED"
            study_questions_path = self.agent.unique_file_path

            # --- [Verification] (VERIFIER), only if preferences.verifyAnswers = true ---
            if self.agent.preferences.get("verify_answers", True):
                verify_result = await self.run_verify_stage(
                    questions_path=self.agent.unique_file_path,
                    question_count=dedup_result["count"],
                    output_path=str(extracted_path.with_name(f"verified_{extracted_path.name}")),
                )
                if not verify_result:
                    print("[ORCHESTRATOR] Error: Failed to obtain verifiedQuestions from the Verifier.")
                    await self.agent.stop()
                    return

                self.agent.verified_file_path = verify_result["file_path"]
                self.agent.pipeline_state["verdicts"] = verify_result.get("verdicts")
                self.agent.pipeline_state["stage"] = "VERIFIED"
                study_questions_path = self.agent.verified_file_path
            else:
                print("[ORCHESTRATOR] verifyAnswers = false: skipping verification (conflicts stay marked).")

            # --- Semantic Topic Analysis (ANALYST) on studyQuestions ---
            grouped_output_path = extracted_path.with_name(f"grouped_{extracted_path.name}")

            analysis_result = await self.run_analysis_stage(
                verified_questions_path=study_questions_path,
                output_groups_path=str(grouped_output_path),
                preferences=self.agent.preferences,
            )
            if not analysis_result:
                print("[ORCHESTRATOR] Error: Failed to obtain grouped topics from the Analyst.")
                await self.agent.stop()
                return

            self.agent.grouped_file_path = analysis_result["file_path"]
            self.agent.pipeline_state["total_topics"] = analysis_result["total_topics"]
            self.agent.pipeline_state["stage"] = "TOPICS_GROUPED"

            print(
                f"[ORCHESTRATOR] Topic grouping complete ({analysis_result['total_topics']} topics). "
                f"File ready at: {self.agent.grouped_file_path}"
            )

            # --- Task Creation (QUESTION_CREATOR) ---
            tasks_output_path = extracted_path.with_name(f"tasks_{extracted_path.name}")

            create_result = await self.run_create_stage(
                grouped_questions_path=self.agent.grouped_file_path,
                output_tasks_path=str(tasks_output_path),
                preferences=self.agent.preferences,
            )
            if not create_result:
                print("[ORCHESTRATOR] Error: Failed to obtain tasks from the Question Creator.")
                await self.agent.stop()
                return

            if create_result.get("count", 0) == 0:
                print("[ORCHESTRATOR] Warning: Question Creator returned 0 tasks. Stopping pipeline.")
                await self.agent.stop()
                return

            self.agent.tasks_file_path = create_result["file_path"]
            self.agent.pipeline_state["tasks_count"] = create_result["count"]
            self.agent.pipeline_state["stage"] = "TASKS_SAVED"

            print(
                f"[ORCHESTRATOR] Task creation complete ({create_result['count']} tasks). "
                f"File ready at: {self.agent.tasks_file_path}"
            )

            await self.agent.stop()

        async def run_extract_stage(self) -> dict[str, Any] | None:
            self.agent.pipeline_state["stage"] = "EXTRACT"

            msg = Message(to=config.EXTRACTOR_JID)
            msg.set_metadata("performative", "query")
            msg.set_metadata("protocol", "ExtractionRequest")
            msg.set_metadata("language", "Files")
            msg.set_metadata("ontology", "Extract text from the received files")
            msg.body = json.dumps(
                {
                    "pdf_paths": self.agent.pdf_paths,
                    "output_path": str(self.agent.output_json_path),
                },
                ensure_ascii=False,
            )

            print(f"[ORCHESTRATOR] Sending ExtractionRequest ({len(self.agent.pdf_paths)} PDF) -> {config.EXTRACTOR_JID}")
            await self.send(msg)

            timeout_sec = max(600, 600 * len(self.agent.pdf_paths))
            reply = await self.receive(timeout=timeout_sec)
            if reply and reply.get_metadata("protocol") == "ReturnParsed":
                data = json.loads(reply.body)
                if reply.get_metadata("performative") == "failure" or "error" in data:
                    print(f"[ORCHESTRATOR] Extractor reported an error: {data.get('error', data)}")
                    return None
                print(f"[ORCHESTRATOR] Received ReturnParsed from {reply.sender}: {data}")
                return data

            print("[ORCHESTRATOR] Timeout: No response from the Extractor.")
            return None

        async def run_fipa_request(
            self,
            receiver: str,
            protocol: str,
            reply_protocol: str,
            content: dict[str, Any],
            timeout_sec: float,
        ) -> dict[str, Any] | None:
            """FIPA-Request: request -> agree/refuse -> inform/failure. A failed stage is retried at most once."""
            for attempt in (1, 2):
                msg_id = f"{self.agent.job_id}-{protocol}-{attempt}"
                msg = Message(to=receiver)
                msg.thread = self.agent.job_id
                msg.set_metadata("performative", "request")
                msg.set_metadata("protocol", protocol)
                msg.set_metadata("language", "JSON")
                msg.set_metadata("ontology", "evilbots-study")
                msg.set_metadata("reply-with", msg_id)
                msg.set_metadata("reply-by", (datetime.now() + timedelta(seconds=timeout_sec)).isoformat(timespec="seconds"))
                msg.body = json.dumps(content, ensure_ascii=False)

                print(f"[ORCHESTRATOR] Sending {protocol} (attempt {attempt}/2) -> {receiver}")
                await self.send(msg)

                result = await self.await_fipa_result(msg_id, reply_protocol, timeout_sec)
                if result is not None:
                    return result
            return None

        async def await_fipa_result(self, msg_id: str, reply_protocol: str, timeout_sec: float) -> dict[str, Any] | None:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_sec
            while (remaining := deadline - loop.time()) > 0:
                reply = await self.receive(timeout=remaining)
                if reply is None:
                    break
                if reply.get_metadata("protocol") != reply_protocol or reply.get_metadata("in-reply-to") != msg_id:
                    print(f"[ORCHESTRATOR] Ignoring unrelated message from {reply.sender} ({reply.get_metadata('protocol')}).")
                    continue

                performative = reply.get_metadata("performative")
                data = json.loads(reply.body or "{}")
                if performative == "agree":
                    print(f"[ORCHESTRATOR] {reply.sender} agreed to {data.get('action')}.")
                    continue
                if performative == "inform":
                    print(f"[ORCHESTRATOR] Received {reply_protocol} from {reply.sender}: {data}")
                    return data
                print(f"[ORCHESTRATOR] {reply.sender} replied {performative}: {data.get('reason')} - {data.get('details')}")
                return None

            print(f"[ORCHESTRATOR] Timeout: no {reply_protocol} before reply-by.")
            return None

        async def run_dedup_stage(self, questions_path: str, question_count: int, output_path: str) -> dict[str, Any] | None:
            self.agent.pipeline_state["stage"] = "DEDUPLICATE"
            return await self.run_fipa_request(
                receiver=config.DEDUPLICATOR_JID,
                protocol="DeduplicationRequest",
                reply_protocol="ReturnDeduplicated",
                content={"action": "deduplicate", "questions_path": questions_path, "output_path": output_path},
                timeout_sec=120 + 60 * (question_count // 100),  # reply-by: now + 2 min (+1 min per 100 embeddings)
            )

        async def run_verify_stage(self, questions_path: str, question_count: int, output_path: str) -> dict[str, Any] | None:
            self.agent.pipeline_state["stage"] = "VERIFY"
            return await self.run_fipa_request(
                receiver=config.VERIFIER_JID,
                protocol="VerificationRequest",
                reply_protocol="ReturnVerified",
                content={
                    "action": "verify-answers",
                    "questions_path": questions_path,
                    "trusted_sources": self.agent.trusted_paths,
                    "output_path": output_path,
                },
                timeout_sec=max(120, 20 * question_count),  # reply-by: now + 20 s x number of questions
            )

        async def run_analysis_stage(
            self,
            verified_questions_path: str,
            output_groups_path: str,
            preferences: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            self.agent.pipeline_state["stage"] = "ANALYZE_TOPICS"

            msg = Message(to=config.ANALYST_JID)
            msg.set_metadata("performative", "query")
            msg.set_metadata("protocol", "AnalysisRequest")
            msg.set_metadata("language", "Format .json")
            msg.set_metadata("ontology", "Group verified questions by topic and optionally order them")
            msg.body = json.dumps(
                {
                    "verified_questions_path": verified_questions_path,
                    "output_path": output_groups_path,
                    "preferences": preferences or {},
                },
                ensure_ascii=False,
            )

            print(f"[ORCHESTRATOR] Sending AnalysisRequest -> {config.ANALYST_JID}")
            await self.send(msg)

            reply = await self.receive(timeout=600)
            if reply and reply.get_metadata("protocol") == "ReturnGroups":
                data = json.loads(reply.body)
                if reply.get_metadata("performative") == "failure" or "error" in data:
                    print(f"[ORCHESTRATOR] Analyst reported an error: {data.get('error', data)}")
                    return None
                print(f"[ORCHESTRATOR] Received ReturnGroups from {reply.sender}: {data}")
                return data

            print("[ORCHESTRATOR] Timeout: No response from the Analyst.")
            return None

        async def run_create_stage(
            self,
            grouped_questions_path: str,
            output_tasks_path: str,
            preferences: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            self.agent.pipeline_state["stage"] = "CREATE_TASKS"

            msg = Message(to=config.QUESTION_CREATOR_JID)
            msg.set_metadata("performative", "query")
            msg.set_metadata("protocol", "CreationRequest")
            msg.set_metadata("language", "Format .json")
            msg.set_metadata("ontology", "Create flashcards, closed, open and calculation tasks from grouped verified questions")
            msg.body = json.dumps(
                {
                    "input_path": grouped_questions_path,
                    "output_path": output_tasks_path,
                    "preferences": preferences or {},
                },
                ensure_ascii=False,
            )

            print(f"[ORCHESTRATOR] Sending CreationRequest -> {config.QUESTION_CREATOR_JID}")
            await self.send(msg)

            reply = await self.receive(timeout=900)
            if reply and reply.get_metadata("protocol") == "ReturnTasks":
                data = json.loads(reply.body)
                if reply.get_metadata("performative") == "failure" or "error" in data:
                    print(f"[ORCHESTRATOR] Question Creator reported an error: {data.get('error', data)}")
                    return None
                print(f"[ORCHESTRATOR] Received ReturnTasks from {reply.sender}: {data}")
                return data

            print("[ORCHESTRATOR] Timeout: No response from the Question Creator.")
            return None

    async def setup(self):
        print(f"[ORCHESTRATOR] Ready to work ({self.jid})")
        self.add_behaviour(self.PipelineBehaviour())
