import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.template import Template

from agents.llm_provider import get_llm_provider


# --- 1. Extractor-specific output schemas ---
class _RawQuestionSchema(BaseModel):
    question: str = Field(description="Cleaned text of the question or topic")
    question_type: str = Field(description="'closed' if the question has answer choices (for example, A, B, C, D); otherwise 'open'")
    options: list[str] = Field(
        description="List of answer choices for closed questions (for example, ['A) ...', 'B) ...']); use an empty list [] for open questions"
    )
    answer: str = Field(description="Correct answer (the indicated choice or answer text), or an empty string '' if none is provided")
    points: float = Field(description="Number of points assigned to the task (for example, 2.0), or 0.0 if no score is given")
    source_file: str = Field(description="Name of the PDF file from which the question was extracted")


class _RawExtractionSchema(BaseModel):
    questions: list[_RawQuestionSchema]


class ExtractedQuestion(BaseModel):
    id: int
    question: str
    question_type: Literal["closed", "open"]
    options: list[str] | None = None
    answer: str | None = None
    points: float | None = None
    weight: float = 1.0
    frequency: int = 1
    source_file: str


class ExtractionOutput(BaseModel):
    questions: list[ExtractedQuestion]


# --- 2. Extractor agent implementation ---
class ExtractorAgent(Agent):
    EXTRACTION_PROMPT = (
        "You are the EXTRACTOR module in an educational multi-agent system. "
        "Carefully analyze all pages of the attached materials (PDF documents, images/screenshots/scans or text "
        "notes) — BOTH the selectable text AND every page image/screenshot (perform complete, accurate OCR on all "
        "screenshots and scans). "
        "If a question starts on one page and continues on the next page, merge both parts into one complete question.\n\n"
        "Extraction rules:\n"
        "1. Extract every question or exam topic along with its assigned answer (if no answer is present, set '').\n"
        "2. Determine the question type: if it includes answer choices (e.g., A, B, C, D or True/False), set "
        "question_type='closed' and put all choices into the 'options' list. Otherwise, set question_type='open' "
        "and return an empty list [] in 'options'.\n"
        "3. If a point value or weight is specified next to or above the question (e.g., '2 pkt', '(1.5p)', '[3p]'), "
        "extract that numeric value into 'points'. If no points are specified, set 0.0.\n"
        "4. Clean up broken line breaks and redundant formatting artifacts, while preserving the exact meaning and formulas.\n"
        "5. LANGUAGE PRESERVATION: Keep all extracted questions, options, and answers strictly in their original "
        "language (e.g., Polish or English). Do NOT translate the extracted content.\n"
        "6. In 'source_file', put the exact filename from which the question was extracted.\n"
        "7. CROSS-PAGE CONTINUATION (NO EMPTY QUESTIONS): Never output an empty question or a standalone question "
        "header/number (e.g., 'Pyt. 5 (1.5p)') as a separate item. If a question looks empty, incomplete, or lacks its "
        "body, options, or answer at the end of a page, check the top of the next page and merge them into a single "
        "complete question (preserving the points from the header)."
    )

    def __init__(self, jid: str, password: str):
        super().__init__(jid, password, verify_security=False)
        self.llm = get_llm_provider()

    @staticmethod
    def _normalize_questions(
        raw_json: str,
        pdf_filename: str,
        start_id: int = 1,
    ) -> list[ExtractedQuestion]:
        raw_parsed = _RawExtractionSchema.model_validate_json(raw_json)
        normalized_questions: list[ExtractedQuestion] = []

        for idx, item in enumerate(raw_parsed.questions, start=start_id):
            q_type: Literal["closed", "open"] = "closed" if item.question_type.strip().lower() == "closed" else "open"
            clean_options = item.options if (q_type == "closed" and len(item.options) > 0) else None
            clean_answer = item.answer.strip() if item.answer and item.answer.strip() else None
            clean_points = float(item.points) if (item.points is not None and item.points > 0) else None
            weight = clean_points if clean_points is not None else 1.0

            normalized_questions.append(
                ExtractedQuestion(
                    id=idx,
                    question=item.question.strip(),
                    question_type=q_type,
                    options=clean_options,
                    answer=clean_answer,
                    points=clean_points,
                    weight=weight,
                    frequency=1,
                    source_file=pdf_filename,
                )
            )

        return normalized_questions

    @staticmethod
    def _parse_request(body: str) -> tuple[list[str], Path]:
        """Obsługuje zarówno listę ścieżek rozdzieloną nową linią, jak i JSON z kluczem 'pdf_paths'."""
        stripped = body.strip()
        custom_output: str | None = None

        if stripped.startswith("{"):
            data = json.loads(stripped)
            pdf_paths = [p.strip() for p in data.get("pdf_paths", []) if p.strip()]
            custom_output = data.get("output_path")
        else:
            pdf_paths = [line.strip() for line in stripped.splitlines() if line.strip()]

        if custom_output:
            out_file = Path(custom_output)
        elif len(pdf_paths) == 1:
            out_file = Path("results") / f"{Path(pdf_paths[0]).stem}.json"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = Path("results") / f"extracted_{timestamp}.json"

        return pdf_paths, out_file

    class ExtractBehaviour(CyclicBehaviour):
        async def run(self):
            msg = await self.receive(timeout=10)
            if not msg:
                return

            pdf_paths, out_file = self.agent._parse_request(msg.body)
            print(f"[EXTRACTOR] Received ExtractionRequest from {msg.sender} for files: {pdf_paths}")

            reply = msg.make_reply()
            reply.set_metadata("protocol", "ReturnParsed")
            reply.set_metadata("language", "Format .json")

            try:
                all_questions: list[ExtractedQuestion] = []

                for idx, pdf_str in enumerate(pdf_paths, start=1):
                    pdf_name = Path(pdf_str).name
                    print(f"[EXTRACTOR] [{idx}/{len(pdf_paths)}] Running text extraction and OCR on: {pdf_name}...")
                    raw_json = await self.agent.llm.generate(
                        system_prompt=self.agent.EXTRACTION_PROMPT,
                        user_prompt=f"Extract all questions, options, answers, and points from '{pdf_name}'.",
                        response_schema=_RawExtractionSchema,
                        pdf_paths=[pdf_str],
                    )
                    normalized_batch = self.agent._normalize_questions(
                        raw_json=raw_json,
                        pdf_filename=pdf_name,
                        start_id=len(all_questions) + 1,
                    )
                    all_questions.extend(normalized_batch)
                    print(f"[EXTRACTOR] Extracted {len(normalized_batch)} question(s) from {pdf_name}.")

                output = ExtractionOutput(questions=all_questions)
                normalized_json = json.dumps(output.model_dump(), indent=2, ensure_ascii=False)

                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(normalized_json, encoding="utf-8")

                reply.set_metadata("performative", "agree")
                reply.body = json.dumps(
                    {
                        "file_path": str(out_file),
                        "count": len(all_questions),
                    },
                    ensure_ascii=False,
                )
                print(f"[EXTRACTOR] Saved {len(all_questions)} question(s) to {out_file}. Sending file path.")
            except Exception as e:
                print(f"[EXTRACTOR] Error during extraction: {e}")
                reply.set_metadata("performative", "failure")
                reply.body = json.dumps({"error": str(e)}, ensure_ascii=False)

            await self.send(reply)

    async def setup(self):
        print(f"[EXTRACTOR] Ready to work ({self.jid})")
        template = Template()
        template.set_metadata("protocol", "ExtractionRequest")
        self.add_behaviour(self.ExtractBehaviour(), template)
