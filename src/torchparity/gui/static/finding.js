import { getJSON } from "./api.js";
import { cell, code, el, hashOf, link, note, panel, plural, row, stat, table, tag } from "./dom.js";
import { statusTag } from "./runs.js";

function noFinding(view) {
  view.page.append(
    panel("Finding", "", note("Pick a finding on the ", link("Groups", hashOf("groups", view.run)), " page.")),
  );
}

function where(m) {
  if (Array.isArray(m.index) && !m.index.length) {
    return "";
  }
  const parts = [];
  if (m.index !== null && m.index !== undefined) {
    parts.push(`at ${Array.isArray(m.index) ? `(${m.index.join(", ")})` : m.index}`);
  }
  if (m.count !== null && m.count !== undefined) {
    parts.push(`${m.count} of ${m.total} differ`);
  }
  return parts.join("; ");
}

const NINE_DIGITS = ["float32", "bfloat16", "float16", "complex64"];

function numberText(number, dtype) {
  if (Object.is(number, -0)) {
    return "-0";
  }
  return NINE_DIGITS.includes(dtype) && Number.isFinite(number) ? String(Number(number.toPrecision(9))) : String(number);
}

function value(given, dtype, className = "") {
  const text = given === null || given === undefined ? "-" : numberText(given, dtype);
  return cell(text, `mono value ${className}`.trim());
}

function mismatchRows(mismatches) {
  return mismatches.map((m) => {
    const head = el(
      "div",
      "",
      el("span", "mono", m.path || "(whole result)"),
      m.source === "detail" ? tag("read from the text", "neutral") : null,
    );
    const kind = el("div", "", m.kind, el("div", "where", [m.severity, m.dtype].filter(Boolean).join(", ")));
    if (m.uncompiled === null && m.compiled === null) {
      const detail = cell(m.detail, "mono");
      detail.colSpan = 5;
      return row(head, kind, detail);
    }
    const bounds = m.error === null || m.error === undefined ? "-" : `${m.error} (allowed ${m.allowed ?? "-"})`;
    const values = [value(m.uncompiled, m.dtype), value(m.compiled, m.dtype, "compiled"), value(m.float64, m.dtype)];
    return row(head, kind, where(m) || "-", ...values, bounds);
  });
}

function differencesPanel(data) {
  const body = [];
  if (data.uncompiled_error) {
    body.push(note(`The uncompiled run ${data.status === "crash" ? "ended with" : "raised"} `, code(data.uncompiled_error), "."));
  }
  for (const finding of data.differences) {
    body.push(el("h3", "", `${finding.config}: ${finding.kind}${finding.severity ? `, ${finding.severity}` : ""}`));
    if (finding.error) {
      body.push(el("pre", "error-text", finding.error));
    }
    if (finding.mismatches.length) {
      const headings = ["Path", "Kind", "Where", "Uncompiled", "Compiled", "Float64", "Error"];
      body.push(table("data values", headings, mismatchRows(finding.mismatches)));
    }
  }
  if (data.crash) {
    const crash = data.crash;
    body.push(el("h3", "", `crash${crash.signal ? `: ${crash.signal}` : ""}`));
    const runs = Object.entries(crash.runs || {}).map(([name, run]) => row(name, statusTag(run.status || "-"), run.detail || ""));
    body.push(table("data", ["Run", "Status", "Detail"], runs));
    if (crash.frames?.length) {
      body.push(el("pre", "error-text", crash.frames.join("\n")));
    }
  }
  if (!body.length) {
    body.push(note("This verdict lists no difference."));
  }
  return panel("Differences", "The uncompiled, compiled, and float64 values of each difference", ...body);
}

const FOLD_AFTER = 8;

function diffRow(line) {
  return el(
    "tr",
    line.state,
    cell(line.left ?? "", "number"),
    cell(line.left_text ?? "", line.left_text === null ? "code-line blank" : "code-line"),
    cell(line.right ?? "", "number"),
    cell(line.right_text ?? "", line.right_text === null ? "code-line blank" : "code-line"),
  );
}

// A long stretch of removed lines, such as the helper classes of a Python program, folds into one row.
function foldRemoved(rows, lines) {
  const out = [];
  let start = 0;
  while (start < rows.length) {
    let end = start;
    while (end < rows.length && lines[end].state === "removed") {
      end += 1;
    }
    if (end - start > FOLD_AFTER) {
      const hidden = rows.slice(start, end);
      const button = el("button", "ghost-button", `Show ${hidden.length} removed lines`);
      button.type = "button";
      const fold = el("tr", "fold", el("td", ""), el("td", "", button), el("td", ""), el("td", ""));
      button.addEventListener("click", () => fold.replaceWith(...hidden));
      out.push(fold);
      start = end;
    } else {
      out.push(rows[start]);
      start += 1;
    }
  }
  return out;
}

function sourcePanel(data) {
  if (data.source_diff === null) {
    return panel(
      "Program",
      "No reduced form yet; torchparity reduce RUN shrinks it",
      el("pre", "source", data.program),
    );
  }
  const rows = foldRemoved(data.source_diff.map(diffRow), data.source_diff);
  const count = (text) => text.trimEnd().split("\n").length;
  const subtitle = `${count(data.program)} lines reduced to ${count(data.reduced)}; red marks what the reduction removed or changed, green what it wrote`;
  return panel("Program and reduced program", subtitle, table("diff", ["", "program.py", "", "reduced.py"], rows));
}

function triagePanel(data) {
  const triage = data.triage;
  if (!triage) {
    return panel("Triage", "", note("Not triaged. ", code("torchparity triage RUN --build NAME=PATHS"), " repeats the first finding of each group."));
  }
  const shows = (flag) => (flag === null || flag === undefined ? "-" : tag(flag ? "shows it" : "does not show it", flag ? "critical" : "good"));
  const configs = table(
    "data",
    ["Configuration", "Result"],
    triage.configs.map((c) => row(c.name, shows(c.shows))),
  );
  const builds = triage.builds.length
    ? table("data", ["Build", "PyTorch", "Status", "Result"], triage.builds.map((b) => row(b.name, b.torch || "", b.status || "", shows(b.shows))))
    : note("No other build was checked.");
  const other = triage.other_device
    ? note(`On ${triage.other_device.device}: ${triage.other_device.mismatch ? "shows it" : "does not show it"} (${triage.other_device.status}).`)
    : null;
  const from = data.triage_folder !== data.folder ? note("From the first finding of the group, ", link(data.triage_folder, hashOf("finding", data.run, data.triage_folder)), ".") : null;
  const facts = el("dl", "stats", stat("Repeats", triage.reproduced || "-"), stat("First shown by", triage.component || "no single stage"));
  const cause = triage.inductor_cause ? note(`Bisection of Inductor: ${triage.inductor_cause.summary}.`) : null;
  const options = triage.options ? note(`Drawn options of Inductor: ${triage.options}.`) : null;
  return panel("Triage", "Each stage of torch.compile and each PyTorch build", facts, cause, options, from, el("h3", "", "Configurations"), configs, other, el("h3", "", "Builds"), builds);
}

export async function renderFinding(view) {
  if (!view.run || !view.folder) {
    noFinding(view);
    return;
  }
  const data = await getJSON("/api/finding", { run: view.run, folder: view.folder });
  if (!view.current()) {
    return;
  }
  const group = data.group;
  const facts = el(
    "dl",
    "stats",
    stat("Status", data.status),
    stat("Device", data.device || "-"),
    stat("Seconds", data.seconds === null || data.seconds === undefined ? "-" : Number(data.seconds).toFixed(1)),
    stat("Group", group ? `${group.stage} ${group.kind}, ${plural(group.count, "program")}` : "none yet"),
  );
  const links = el(
    "p",
    "note",
    group?.bug ? el("span", "", "Found before as ", tag(group.bug, "known"), ". ") : null,
    data.report_folder ? link("Draft of the issue", hashOf("report", data.run, data.folder)) : "No draft yet: torchparity report writes one.",
  );
  view.page.append(
    panel(data.folder, data.path, facts, links),
    differencesPanel(data),
    el("div", "columns", sourcePanel(data), triagePanel(data)),
  );
}
