import fcntl
import json
import os
import shlex
import sys
import tempfile
import time
from pathlib import Path
from typing import IO

import torch

RUN_RECORD = "run.json"
RESULTS = "results.jsonl"
# The browser interface holds the lock for a moment to see whether a command has it.
LOCK_SECONDS = 1.0


class RunBusy(RuntimeError):
    """Another command holds the lock of a run folder."""


class RunFolderUnusable(RuntimeError):
    """A run folder cannot be made or written."""


def quoted(path: Path | str) -> str:
    """Return a path as an argument of a shell command that the user can copy."""
    return shlex.quote(str(path))


def write_text(path: Path, text: str) -> None:
    """Write a file through a temporary file and a rename; a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w") as out:
            out.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_json(path: Path, value) -> None:
    """Write a JSON file through a temporary file and a rename."""
    write_text(path, json.dumps(value, indent=2) + "\n")


def read_json(path: Path) -> dict | None:
    """Return the object of a JSON file, or None when it is missing or damaged; a damaged file is reported."""
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print(f"skipped {path}: the file is damaged ({exc})", file=sys.stderr, flush=True)
        return None
    if not isinstance(value, dict):
        print(f"skipped {path}: the file holds no JSON object", file=sys.stderr, flush=True)
        return None
    return value


def read_results(run: Path) -> list[dict]:
    """Return the records of results.jsonl, skipping and reporting each damaged line."""
    path = run / RESULTS
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if not isinstance(record, dict) or "seed" not in record or "status" not in record:
            print(f"skipped line {number} of {path}: the line is damaged", file=sys.stderr, flush=True)
            continue
        records.append(record)
    return records


def latest_records(records: list[dict]) -> list[dict]:
    """Return the last record of each seed and device, the outcome of the latest check."""
    latest = {(r.get("family"), r["seed"], r.get("device")): r for r in records}
    return list(latest.values())


def open_results(run: Path) -> IO[str]:
    """Open results.jsonl for appending, starting on a fresh line after a line that a killed run cut."""
    path = run / RESULTS
    cut = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    out = path.open("a")
    if cut:
        out.write("\n")
    return out


def lock_run(run: Path, command: str) -> IO[str]:
    """Take the lock of a run folder for the life of the returned file, or raise RunBusy or RunFolderUnusable."""
    try:
        run.mkdir(parents=True, exist_ok=True)
        handle = (run / ".lock").open("a")
    except OSError as exc:
        raise RunFolderUnusable(f"cannot write to the run folder {run}: {exc.strerror}; pick another folder") from None
    deadline = time.monotonic() + LOCK_SECONDS
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() < deadline:
                time.sleep(0.05)
                continue
            handle.close()
            raise RunBusy(
                f"another torchparity command is writing to {run}; wait for it to end, or pick another folder"
            ) from None
    handle.truncate(0)
    handle.write(f"{command} {os.getpid()}\n")
    handle.flush()
    return handle


def running_build() -> dict:
    """Return the version, git commit, and folder of the PyTorch that this process imported."""
    return {
        "torch": torch.__version__,
        "git": torch.version.git_version,
        "path": str(Path(torch.__file__).parent),
        "python": sys.version.split()[0],
    }


def same_build(a: dict, b: dict) -> bool:
    """Return whether two build records name the same PyTorch build."""
    return a.get("torch") == b.get("torch") and a.get("git") == b.get("git")


def build_note(run: Path) -> str | None:
    """Return a note when the run was made with another PyTorch build than the one this command imports."""
    record = read_json(run / RUN_RECORD) or {}
    made = record.get("build")
    if not made:
        return None
    here = running_build()
    if same_build(made, here):
        return None
    return (
        f"note: this run was made with PyTorch {made.get('torch')} ({made.get('path')}); "
        f"this command runs PyTorch {here['torch']} ({here['path']})"
    )
