"""Runs the test groups from data/ one after another; each group's results go to its own folder.

Start the XMPP server first (`spade run` in another terminal), then from the project folder:
    python data/run_tests.py                          # all groups
    python data/run_tests.py deduplikacja weryfikacja # selected groups
    python data/run_tests.py --dry-run                # only print the commands

Results: results/tests_<date_time>/<group>/ (questions.json, unique_questions.json, verified_questions.json, ...).
"""
import argparse
import json
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA = Path("data")
TRUSTED = ["--trusted", str(DATA / "wyklady")]

# group name -> main.py arguments (paths relative to the project folder)
GROUPS: dict[str, list[str]] = {
    "podstawowe": [str(DATA / "test1.pdf"), str(DATA / "test2.pdf")],
    "ekstrakcja": [str(DATA / "ekstrakcja")],
    "deduplikacja": [str(DATA / "deduplikacja"), *TRUSTED],
    "deduplikacja_bez_weryfikacji": [str(DATA / "deduplikacja"), "--no-verify"],
    "weryfikacja": [str(DATA / "weryfikacja"), *TRUSTED],
}


def xmpp_server_running(host: str = "localhost", port: int = 5222) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def summarize(run_dir: Path) -> str:
    """Short summary of a run, read from its result files."""
    def load(name: str) -> dict | None:
        path = run_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    parts = []
    if (q := load("questions.json")) is not None:
        parts.append(f"extracted {len(q['questions'])}")
    if (u := load("unique_questions.json")) is not None:
        parts.append(f"unique {len(u['questions'])} (merged {sum(len(e['merged']) for e in u['mergeLog'])}, conflicts {len(u['conflicts'])})")
    if (v := load("verified_questions.json")) is not None:
        verdicts = {}
        for item in v["questions"]:
            verdicts[item["verdict"]] = verdicts.get(item["verdict"], 0) + 1
        parts.append(f"verified {len(v['questions'])} {verdicts}")
    if (g := load("grouped_questions.json")) is not None:
        parts.append(f"topics {g['total_topics']}")
    if (t := load("tasks_questions.json")) is not None:
        parts.append(f"tasks {len(t['tasks'])}")
    return ", ".join(parts) or "no result files"


def main() -> int:
    parser = argparse.ArgumentParser(description="Runs the EvilBots test groups from data/.")
    parser.add_argument("groups", nargs="*", metavar="GROUP", help=f"groups to run (default: all): {', '.join(GROUPS)}")
    parser.add_argument("--dry-run", action="store_true", help="only print the commands")
    args = parser.parse_args()
    unknown = [g for g in args.groups if g not in GROUPS]
    if unknown:
        parser.error(f"unknown group(s): {', '.join(unknown)} (available: {', '.join(GROUPS)})")
    groups = args.groups or list(GROUPS)

    out_root = Path("results") / f"tests_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    commands = {g: [sys.executable, "main.py", *GROUPS[g], "--output-dir", str(out_root / g)] for g in groups}

    if args.dry_run:
        for cmd in commands.values():
            print(" ".join(cmd[1:]))
        return 0
    if not xmpp_server_running():
        print("Error: no XMPP server on localhost:5222 - start `spade run` in another terminal first.")
        return 1

    summary: dict[str, str] = {}
    for i, (group, cmd) in enumerate(commands.items(), start=1):
        print(f"\n===== [{i}/{len(commands)}] {group}: python {' '.join(cmd[1:])}\n", flush=True)
        code = subprocess.run(cmd, cwd=PROJECT).returncode
        summary[group] = summarize(PROJECT / out_root / group) + ("" if code == 0 else f" (exit code {code})")

    print(f"\n===== Summary - results in {out_root}/ (expected results: data/README.md)")
    for group, text in summary.items():
        print(f"  {group:<30} {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
