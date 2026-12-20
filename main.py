from datetime import datetime
import sys
import asyncio
from pathlib import Path
import spade

from config import config
from agents.extractor import ExtractorAgent
from agents.orchestrator import OrchestratorAgent
from agents.analyst import AnalystAgent
from agents.question_creator import QuestionCreatorAgent


def collect_pdf_files(args: list[str]) -> list[Path]:
    """Collects a list of PDF files from CLI arguments (supports both individual files and entire directories)."""
    pdf_files: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            pdf_files.extend(sorted(p.glob("*.pdf")))
        elif p.is_file() and p.suffix.lower() == ".pdf":
            pdf_files.append(p)
        else:
            raise FileNotFoundError(f"Invalid PDF file or directory: '{arg}'")
    return pdf_files


async def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py path/to/file1.pdf [path/to/file2.pdf ... | path/to/folder/]")
        return

    try:
        pdf_paths = collect_pdf_files(sys.argv[1:])
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if not pdf_paths:
        print("Error: Nie znaleziono żadnych plików PDF do przetworzenia.")
        return

    results_dir = Path("results")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_json_path = results_dir / f"questions_{timestamp}.json"

    extractor = ExtractorAgent(jid=config.EXTRACTOR_JID, password=config.AGENT_PASSWORD)
    analyst = AnalystAgent(jid=config.ANALYST_JID, password=config.AGENT_PASSWORD)
    creator = QuestionCreatorAgent(jid=config.QUESTION_CREATOR_JID, password=config.AGENT_PASSWORD)
    orchestrator = OrchestratorAgent(
        jid=config.ORCHESTRATOR_JID,
        password=config.AGENT_PASSWORD,
        pdf_paths=[str(p) for p in pdf_paths],
        output_json_path=str(output_json_path),
    )

    await extractor.start(auto_register=True)
    await analyst.start(auto_register=True)
    await creator.start(auto_register=True)
    await orchestrator.start(auto_register=True)

    while orchestrator.is_alive():
        await asyncio.sleep(0.5)

    await extractor.stop()
    await analyst.stop()
    await creator.stop()


if __name__ == "__main__":
    spade.run(main())
