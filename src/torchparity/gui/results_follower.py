import json
import os
import threading
from collections import Counter
from pathlib import Path

from torchparity.run_folder import RESULTS


class ResultsFollower:
    """The latest record of each program of a run, kept current by reading results.jsonl from its last offset."""

    def __init__(self, run: Path) -> None:
        self.path = run / RESULTS
        self.offset = 0
        self.inode: int | None = None
        self.latest: dict[tuple, dict] = {}
        self.damaged = 0
        self.lock = threading.Lock()

    def read_new(self) -> int:
        """Read the lines added since the last call and return how many records they held.

        A line without its newline waits for the next call, since fuzz may still be writing it.
        A file that shrank or was replaced is read again from its start.
        """
        with self.lock:
            try:
                stat = self.path.stat()
            except FileNotFoundError:
                self._restart(None)
                return 0
            if stat.st_ino != self.inode or stat.st_size < self.offset:
                self._restart(stat.st_ino)
            if stat.st_size == self.offset:
                return 0
            with self.path.open("rb") as results:
                results.seek(self.offset)
                chunk = results.read(stat.st_size - self.offset)
            complete = chunk[: chunk.rfind(b"\n") + 1]
            self.offset += len(complete)
            added = 0
            for line in complete.splitlines():
                if not line.strip():
                    continue
                record = _record(line)
                if record is None:
                    self.damaged += 1
                    continue
                self.latest[(record.get("family"), record["seed"], record.get("device"))] = record
                added += 1
            return added

    def records(self) -> list[dict]:
        """Return the latest record of each family, seed, and device read so far."""
        with self.lock:
            return list(self.latest.values())

    def counts(self) -> dict[str, int]:
        """Return the number of programs by status, most common first."""
        return dict(Counter(r["status"] for r in self.records()).most_common())

    def _restart(self, inode: int | None) -> None:
        self.offset = 0
        self.inode = inode
        self.latest = {}
        self.damaged = 0


def _record(line: bytes) -> dict | None:
    try:
        record = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(record, dict) or "seed" not in record or "status" not in record:
        return None
    return record


def writer_alive(run: Path) -> str | None:
    """Return the command that holds the lock of a run, such as "fuzz 1234", while its process lives."""
    try:
        text = (run / ".lock").read_text().strip()
    except OSError:
        return None
    command, _, pid = text.rpartition(" ")
    if not command or not pid.isdigit():
        return None
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    # The lock file keeps the last process id after the command ends, and Linux may give that id to another program.
    if Path("/proc/self").exists():
        try:
            if b"torchparity" not in Path(f"/proc/{pid}/cmdline").read_bytes():
                return None
        except OSError:
            return None
    return text
