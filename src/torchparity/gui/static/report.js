import { getJSON } from "./api.js";
import { code, el, hashOf, link, note, panel } from "./dom.js";

async function copyText(text, textarea) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // A page that is not a secure context has no clipboard API; a selection copies the same text.
    textarea.select();
    return document.execCommand("copy");
  }
}

export async function renderReport(view) {
  if (!view.run || !view.folder) {
    view.page.append(panel("Report", "", note("Pick a finding on the ", link("Groups", hashOf("groups", view.run)), " page.")));
    return;
  }
  const data = await getJSON("/api/report", { run: view.run, folder: view.folder });
  if (!view.current()) {
    return;
  }
  const back = link(`Finding ${data.folder}`, hashOf("finding", data.run, data.folder));
  if (data.report === null) {
    view.page.append(
      panel("Report", "", note("No draft yet. ", code(data.command), " writes report.md and repro.py."), note(back)),
    );
    return;
  }
  const draft = el("textarea", "draft");
  draft.id = "draft";
  draft.readOnly = true;
  draft.value = data.report;
  draft.setAttribute("aria-label", "Draft of the issue");
  const status = el("span", "copied", "");
  status.setAttribute("role", "status");
  const button = el("button", "primary-button", "Copy the draft");
  button.id = "copy-draft";
  button.type = "button";
  button.addEventListener("click", async () => {
    const copied = await copyText(data.report, draft);
    status.textContent = copied ? "Copied" : "The browser refused to copy; select the text and copy it";
  });
  const from = data.report_folder !== data.folder ? note(`The draft of the group, saved in ${data.report_folder}.`) : null;
  const subtitle = "report.md, as torchparity report wrote it, ready for an issue of PyTorch";
  view.page.append(panel("Draft of the issue", subtitle, el("div", "toolbar", button, status, back), from, draft));
  if (data.script) {
    view.page.append(panel("repro.py", "The script that the draft names", el("pre", "source", data.script)));
  }
}
