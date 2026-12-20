import json
from pathlib import Path
from typing import Any
from spade.agent import Agent
from spade.behaviour import OneShotBehaviour
from spade.message import Message

from config import config

DEFAULT_PREFERENCES: dict[str, Any] = {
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
    ):
        super().__init__(jid, password, verify_security=False)
        self.pdf_paths = pdf_paths
        self.output_json_path = output_json_path
        self.preferences: dict[str, Any] = {**DEFAULT_PREFERENCES, **(preferences or {})}
        self.pipeline_state: dict[str, Any] = {
            "stage": "INIT",
            "processed_files": [],
        }
        self.extracted_file_path: str | None = None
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

            # --- Stage 2: Semantic Topic Analysis (ANALYST) ---
            extracted_path = Path(self.agent.extracted_file_path)
            grouped_output_path = extracted_path.with_name(f"grouped_{extracted_path.name}")

            analysis_result = await self.run_analysis_stage(
                verified_questions_path=str(extracted_path),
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
