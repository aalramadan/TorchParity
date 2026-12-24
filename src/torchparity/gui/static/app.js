import { renderBuilds } from "./builds.js";
import { $, hashOf } from "./dom.js";
import { renderFinding } from "./finding.js";
import { renderGroups } from "./groups.js";
import { renderReport } from "./report.js";
import { renderRuns } from "./runs.js";
import { setupTheme } from "./theme.js";

const PAGES = {
  runs: renderRuns,
  groups: renderGroups,
  finding: renderFinding,
  report: renderReport,
  builds: renderBuilds,
};

// The run and the finding last shown, which the tabs of the other pages open.
const chosen = { run: null, folder: null };
let shown = 0;
let stopPage = null;

function parseHash() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const page = PAGES[parts[0]] ? parts[0] : "runs";
  let run = null;
  try {
    run = parts[1] ? decodeURIComponent(parts[1]) : null;
  } catch {
    throw new Error(`the address ${location.hash} names no page`);
  }
  const folder = parts.length > 3 ? parts.slice(2).join("/") : null;
  return { page, run, folder };
}

function updateTabs(page) {
  const run = chosen.run;
  const folder = chosen.folder;
  $("tab-groups").href = hashOf("groups", run);
  $("tab-finding").href = hashOf("finding", folder && run, folder);
  $("tab-report").href = hashOf("report", folder && run, folder);
  for (const name of Object.keys(PAGES)) {
    const tab = $(`tab-${name}`);
    if (name === page) {
      tab.setAttribute("aria-current", "page");
    } else {
      tab.removeAttribute("aria-current");
    }
  }
  $("context").textContent = [run, folder].filter(Boolean).join(" / ");
}

function showError(error) {
  const banner = $("banner");
  banner.textContent = error ? String(error.message || error) : "";
  banner.hidden = !error;
}

async function show() {
  const token = ++shown;
  stopPage?.();
  stopPage = null;
  showError(null);
  let route;
  try {
    route = parseHash();
  } catch (error) {
    showError(error);
    return;
  }
  if (route.run) {
    if (route.run !== chosen.run) {
      chosen.folder = null;
    }
    chosen.run = route.run;
  }
  if (route.folder) {
    chosen.folder = route.folder;
  }
  updateTabs(route.page);
  const page = $("page");
  page.replaceChildren();
  page.dataset.page = route.page;
  page.dataset.ready = "false";
  const view = {
    page,
    run: route.run ?? chosen.run,
    folder: route.folder ?? chosen.folder,
    showError,
    current: () => token === shown,
    onStop: (stop) => {
      stopPage = stop;
    },
    choose: (run) => {
      chosen.run = run;
      updateTabs(route.page);
    },
  };
  try {
    await PAGES[route.page](view);
  } catch (error) {
    if (view.current()) {
      showError(error);
    }
  }
  if (view.current()) {
    page.dataset.ready = "true";
  }
}

setupTheme();
window.addEventListener("hashchange", show);
show();
