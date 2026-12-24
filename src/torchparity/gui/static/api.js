export class RequestError extends Error {}

// A copy that `torchparity gui --export` wrote holds each answer as a JSON file, as a meta tag of its page says.
function isStatic() {
  return document.querySelector('meta[name="torchparity-pages"]')?.content === "static";
}

export function staticFile(path, params = {}) {
  const parts = [path.replace(/^\/api\//, "")];
  if (params.run) {
    parts.push(params.run);
  }
  if (params.folder) {
    parts.push(params.folder);
  }
  return `data/${parts.join("/")}.json`;
}

export async function getJSON(path, params = {}) {
  let url;
  if (isStatic()) {
    url = staticFile(path, params);
  } else {
    const query = new URLSearchParams(params).toString();
    url = query ? `${path}?${query}` : path;
  }
  let response;
  try {
    response = await fetch(url, { cache: "no-store" });
  } catch {
    throw new RequestError(isStatic() ? `cannot load ${url}` : "the server does not answer; start torchparity gui again");
  }
  let data;
  try {
    data = await response.json();
  } catch {
    throw new RequestError(`the server answered ${response.status} without JSON`);
  }
  if (!response.ok) {
    throw new RequestError(data.error || `the server answered ${response.status}`);
  }
  return data;
}

export function followsLiveRuns() {
  return !isStatic();
}
