import argparse
from pathlib import Path

from torchparity.gui.server import DEFAULT_PORT, serve


def add_gui_parser(sub) -> None:
    """Add the gui subcommand to the subparsers of the torchparity command line."""
    gui = sub.add_parser(
        "gui",
        help="show run folders in the browser: runs, groups, findings, report drafts, and builds",
        description="Serve a read-only browser interface for one or more run folders on a local port.",
    )
    gui.add_argument("runs", nargs="+", type=Path, metavar="RUN", help="a run folder with results.jsonl")
    gui.add_argument(
        "--host", default="127.0.0.1", help="the address to listen on (default 127.0.0.1, this machine only)"
    )
    gui.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"the port (default {DEFAULT_PORT}; 0 picks a free one)"
    )
    gui.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="another host name that the browser may use for this server, such as the name of this machine",
    )
    gui.add_argument("--open", action="store_true", help="open the page in the browser")


def run_gui(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Serve the run folders until Ctrl+C."""
    try:
        serve(args.runs, args.host, args.port, args.allow_host, args.open)
    except ValueError as exc:
        parser.error(str(exc))
    return 0
