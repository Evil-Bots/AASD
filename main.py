from datetime import datetime
import argparse
import asyncio
from pathlib import Path
import spade

from config import config
from agents.extractor import ExtractorAgent
from agents.orchestrator import OrchestratorAgent
from agents.analyst import AnalystAgent
from agents.question_creator import QuestionCreatorAgent
from agents.deduplicator import DeduplicatorAgent
from agents.verifier import VerifierAgent


# clientMaterials: PDF files, images (screenshots, scans) and text notes
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt"}


def collect_material_files(args: list[str]) -> list[Path]:
    """Collects material files from CLI arguments (supports both individual files and entire directories)."""
    files: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            files.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS))
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(p)
        else:
            raise FileNotFoundError(
                f"Invalid material file or directory: '{arg}' (supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))})"
            )
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EvilBots: turns study materials into an ordered study set.")
    parser.add_argument("materials", nargs="+", help="material files (PDF, PNG, JPG, WEBP, TXT) or folders")
    parser.add_argument(
        "-t", "--trusted", nargs="+", default=[], metavar="PATH",
        help="lecture materials (trustedSources) the VERIFIER compares answers with",
    )
    parser.add_argument(
        "--no-verify", action="store_true",
        help="skip answer verification (preferences.verifyAnswers = false)",
    )
    parser.add_argument(
        "-o", "--output-dir", metavar="DIR",
        help="folder for this run's results (default: results/<date_time>/)",
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    verify_answers = not args.no_verify

    try:
        pdf_paths = collect_material_files(args.materials)
        trusted_paths = collect_material_files(args.trusted)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if not pdf_paths:
        print("Error: Nie znaleziono żadnych materiałów (PDF, obrazy, pliki tekstowe) do przetworzenia.")
        return
    if not verify_answers and trusted_paths:
        print("Warning: --trusted is ignored with --no-verify (trustedSources are used only by the VERIFIER).")

    # Every run gets its own folder: questions.json, unique_questions.json, verified_questions.json, ...
    run_dir = Path(args.output_dir) if args.output_dir else Path("results") / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_json_path = run_dir / "questions.json"
    print(f"Results of this run: {run_dir}/")

    extractor = ExtractorAgent(jid=config.EXTRACTOR_JID, password=config.AGENT_PASSWORD)
    analyst = AnalystAgent(jid=config.ANALYST_JID, password=config.AGENT_PASSWORD)
    creator = QuestionCreatorAgent(jid=config.QUESTION_CREATOR_JID, password=config.AGENT_PASSWORD)
    deduplicator = DeduplicatorAgent(jid=config.DEDUPLICATOR_JID, password=config.AGENT_PASSWORD)
    verifier = VerifierAgent(jid=config.VERIFIER_JID, password=config.AGENT_PASSWORD)
    orchestrator = OrchestratorAgent(
        jid=config.ORCHESTRATOR_JID,
        password=config.AGENT_PASSWORD,
        pdf_paths=[str(p) for p in pdf_paths],
        output_json_path=str(output_json_path),
        trusted_paths=[str(p) for p in trusted_paths],
        preferences={"verify_answers": verify_answers},
    )

    await extractor.start(auto_register=True)
    await deduplicator.start(auto_register=True)
    await verifier.start(auto_register=True)
    await analyst.start(auto_register=True)
    await creator.start(auto_register=True)
    await orchestrator.start(auto_register=True)

    while orchestrator.is_alive():
        await asyncio.sleep(0.5)

    await extractor.stop()
    await deduplicator.stop()
    await verifier.stop()
    await analyst.stop()
    await creator.stop()


if __name__ == "__main__":
    spade.run(main())
