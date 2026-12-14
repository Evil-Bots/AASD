import json
from pathlib import Path
from typing import Any
from spade.agent import Agent
from spade.behaviour import OneShotBehaviour
from spade.message import Message

from config import config


class OrchestratorAgent(Agent):
    def __init__(self, jid: str, password: str, pdf_paths: list[str], output_json_path: str):
        super().__init__(jid, password, verify_security=False)
        self.pdf_paths = pdf_paths
        self.output_json_path = output_json_path
        self.pipeline_state: dict[str, Any] = {
            "stage": "INIT",
            "processed_files": [],
        }
        self.extracted_file_path: str | None = None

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

    async def setup(self):
        print(f"[ORCHESTRATOR] Ready to work ({self.jid})")
        self.add_behaviour(self.PipelineBehaviour())
