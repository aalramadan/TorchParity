import argparse
from pathlib import Path

from torchparity.gui.server import DEFAULT_PORT, serve
from torchparity.gui.static_export import export_pages


def port_number(text: str) -> int:
    """Return a port from 0 to 65535 from a command line value."""
    if not (text.isdecimal() and int(text) <= 65535):
        raise argparse.ArgumentTypeError(f"{text} is not a port from 0 to 65535")
    return int(text)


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
        "--port", type=port_number, default=DEFAULT_PORT, help=f"the port (default {DEFAULT_PORT}; 0 picks a free one)"
    )
    gui.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="another host name that the browser may use for this server, such as the name of this machine",
    )
    gui.add_argument("--open", action="store_true", help="open the page in the browser")
    gui.add_argument(
        "--export",
        type=Path,
        metavar="DIR",
        help="write the pages and the JSON of the runs into this new folder for a static host, such as GitHub Pages,"
        " in place of serving them",
    )


def run_gui(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Serve the run folders until Ctrl+C, or write them as static pages with --export."""
    try:
        if args.export is None:
            serve(args.runs, args.host, args.port, args.allow_host, args.open)
            return 0
        count = export_pages(args.runs, args.export)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        parser.error(f"cannot write {exc.filename}: {exc.strerror}")
    print(
        f"saved the pages and {count} JSON files in {args.export}; a static server shows them, such as "
        f"python -m http.server --directory {args.export}"
    )
    return 0
