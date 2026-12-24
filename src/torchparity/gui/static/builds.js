import { getJSON } from "./api.js";
import { el, hashOf, link, note, outsideLink, panel, row, table, tag } from "./dom.js";

const STATE_KINDS = { present: "critical", gone: "good", unclear: "warning" };

export async function renderBuilds(view) {
  const data = await getJSON("/api/builds");
  if (!view.current()) {
    return;
  }
  const headings = ["Bug", "Title", "Config", ...data.columns.map((c) => c.label), "Found in these runs"];
  const rows = data.bugs.map((bug) => {
    const states = data.columns.map((column) => {
      const state = bug.states[column.key];
      return state ? tag(state, STATE_KINDS[state] || "neutral") : el("span", "muted", "-");
    });
    const found = el(
      "div",
      "",
      ...bug.found.map((f) => el("div", "", link(`${f.run}: ${f.folder}`, hashOf("finding", f.run, f.folder)), ` (${f.count})`)),
    );
    return row(el("span", "mono", bug.id), outsideLink(bug.title, bug.issue), bug.config, ...states, found);
  });
  const explain = note(
    "A run records on its own PyTorch whether each bug of its family is still present; triage with --build adds the ",
    "result of each other build for the groups that match a bug. A dash marks a bug that no served run checked.",
  );
  const subtitle = `${data.bugs.length} bugs found before, ${data.columns.length} PyTorch builds`;
  view.page.append(panel("Builds", subtitle, table("data builds", headings, rows), explain));
}
