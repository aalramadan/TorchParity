import { followsLiveRuns, getJSON } from "./api.js";
import { code, el, hashOf, link, note, panel, plural, row, table, tag } from "./dom.js";

const POLL_MS = 3000;
const SINGULAR = { findings: "finding", errors: "error", crashes: "crash" };
const STATUS_KINDS = {
  ok: "good",
  mismatch: "critical",
  crash: "critical",
  error: "warning",
  timeout: "warning",
  nondeterministic: "warning",
};

export function statusTag(status, count) {
  return tag(count === undefined ? status : `${status} ${count}`, STATUS_KINDS[status] || "neutral");
}

function runRow(run) {
  const counts = el("div", "chips", ...Object.entries(run.counts).map(([status, n]) => statusTag(status, n)));
  const saved = Object.entries(run.saved)
    .filter(([, n]) => n > 0)
    .map(([kind, n]) => plural(n, SINGULAR[kind] || kind, kind))
    .join(", ");
  const state = run.writer ? tag(`running: ${run.writer}`, "live") : el("span", "muted", "not running");
  const name = el("div", "", link(run.id, hashOf("groups", run.id), "strong"), el("div", "where", run.path));
  return row(
    name,
    run.family || "",
    run.build ? `${run.build.torch} (${run.build.git})` : "",
    run.started || "",
    String(run.programs),
    counts,
    saved || "none",
    state,
  );
}

function runsTable(data) {
  const rows = data.runs.map(runRow);
  return table("data runs", ["Run", "Family", "PyTorch", "Started", "Programs", "By status", "Saved", "State"], rows);
}

// Keeps the keyboard focus on the link of a run whose row the new table replaces.
function replaceTable(body, fresh) {
  const focused = body.contains(document.activeElement) ? document.activeElement.getAttribute("href") : null;
  body.replaceChildren(fresh);
  if (focused) {
    [...body.querySelectorAll("a")].find((anchor) => anchor.getAttribute("href") === focused)?.focus();
  }
}

export async function renderRuns(view) {
  const data = await getJSON("/api/runs");
  if (!view.current()) {
    return;
  }
  const live = followsLiveRuns();
  const body = el("div", "", runsTable(data));
  const footer = note(
    live
      ? "The page reads results.jsonl of each run on from where it stopped, every few seconds, and so follows a running "
      : "A copy of the pages, as torchparity gui --export wrote it.",
    live ? code("torchparity fuzz") : null,
    live ? "." : null,
  );
  view.page.append(panel("Runs", `${data.runs.length} run folders, the last outcome of each program`, body, footer));
  if (!live) {
    return;
  }
  let shown = JSON.stringify(data);
  const timer = setInterval(async () => {
    try {
      const fresh = await getJSON("/api/runs");
      if (view.current()) {
        const text = JSON.stringify(fresh);
        if (text !== shown) {
          shown = text;
          replaceTable(body, runsTable(fresh));
        }
        view.showError(null);
      }
    } catch (error) {
      if (view.current()) {
        view.showError(error);
      }
    }
  }, POLL_MS);
  view.onStop(() => clearInterval(timer));
}
