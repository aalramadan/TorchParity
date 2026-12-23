import { getJSON } from "./api.js";
import { code, el, hashOf, link, note, panel, row, table, tag } from "./dom.js";
import { statusTag } from "./runs.js";

const FIRST_ROWS = 200;

export function runPicker(runs, current, page) {
  const select = el("select", "", ...runs.map((run) => el("option", "", run.id)));
  select.value = current;
  select.setAttribute("aria-label", "Run");
  select.addEventListener("change", () => {
    location.hash = hashOf(page, select.value);
  });
  return el("label", "picker", el("span", "", "Run "), select);
}

function groupRow(run, group, number) {
  const first = group.folders[0];
  const before = group.bug ? el("div", "", tag(group.bug, "known"), el("div", "where", group.title || "")) : tag("new", "new");
  const triage = group.triage
    ? `repeats ${group.triage.reproduced}${group.triage.component ? `, first in ${group.triage.component}` : ""}`
    : "not triaged";
  return row(
    String(number + 1),
    String(group.count),
    group.config,
    group.stage,
    group.kind,
    el("span", "mono", group.cause || "-"),
    before,
    triage,
    first ? link(first, hashOf("finding", run, first)) : "",
  );
}

function findingRows(run, findings, limit) {
  return findings.slice(0, limit).map((finding) =>
    row(
      link(finding.folder, hashOf("finding", run, finding.folder)),
      statusTag(finding.status),
      finding.severity,
      finding.configs.join(", "),
      finding.reduced ? `${finding.lines} lines` : "not reduced",
      finding.group === null ? "" : String(finding.group + 1),
      finding.report ? link("draft", hashOf("report", run, finding.folder)) : "",
    ),
  );
}

export async function renderGroups(view) {
  const listing = await getJSON("/api/runs");
  if (!listing.runs.length) {
    return;
  }
  const run = listing.runs.some((r) => r.id === view.run) ? view.run : listing.runs[0].id;
  view.choose(run);
  const data = await getJSON("/api/groups", { run });
  if (!view.current()) {
    return;
  }
  const picker = runPicker(listing.runs, run, "groups");
  const groups = data.groups.length
    ? table(
        "data groups",
        ["#", "Programs", "Config", "Stage", "Kind", "Cause", "Found before", "Triage", "First finding"],
        data.groups.map((group, number) => groupRow(run, group, number)),
      )
    : note("No reduced finding yet. ", code(`torchparity reduce ${data.path}`), " shrinks the findings and groups them.");
  const source =
    data.source === "groups.json"
      ? "from groups.json, which torchparity triage wrote"
      : "from the reduced findings, as torchparity groups lists them";
  view.page.append(panel(`Groups of ${run}`, `${data.groups.length} groups, ${source}`, picker, groups));

  const headings = ["Folder", "Status", "Severity", "Configs", "Reduced", "Group", "Report"];
  const findings = table("data findings", headings, findingRows(run, data.findings, FIRST_ROWS));
  const more = el("div", "");
  if (data.findings.length > FIRST_ROWS) {
    const button = el("button", "ghost-button", `Show all ${data.findings.length}`);
    button.type = "button";
    button.addEventListener("click", () => {
      findings.tBodies[0].replaceChildren(...findingRows(run, data.findings, data.findings.length));
      button.remove();
    });
    more.append(button);
  }
  view.page.append(panel("Saved findings", `${data.findings.length} folders of findings, errors, and crashes`, findings, more));
}
