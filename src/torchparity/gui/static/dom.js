export const $ = (id) => document.getElementById(id);

// Builds an element with its class and its children; strings become text, never markup.
export function el(tag, className = "", ...children) {
  const element = document.createElement(tag);
  if (className) {
    element.className = className;
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) {
      continue;
    }
    element.append(child instanceof Node ? child : String(child));
  }
  return element;
}

export function link(text, href, className = "") {
  const anchor = el("a", className, text);
  anchor.href = href;
  return anchor;
}

// An outside address only when it is a plain https link, such as an issue of PyTorch.
export function outsideLink(text, href) {
  if (typeof href !== "string" || !href.startsWith("https://")) {
    return el("span", "", text);
  }
  const anchor = link(text, href);
  anchor.rel = "noreferrer";
  anchor.target = "_blank";
  return anchor;
}

export function table(className, headings, rows) {
  const head = el("thead", "", el("tr", "", ...headings.map((h) => el("th", "", h))));
  return el("table", className, head, el("tbody", "", ...rows));
}

export function row(...cells) {
  return el("tr", "", ...cells.map((cell) => (cell instanceof HTMLTableCellElement ? cell : el("td", "", cell))));
}

export function cell(content, className) {
  return el("td", className, content);
}

export function panel(title, subtitle, ...body) {
  const head = el("header", "panel-head", el("div", "", el("h2", "", title), subtitle ? el("p", "subtitle", subtitle) : null));
  return el("section", "panel", head, el("div", "panel-body", ...body));
}

export function tag(text, kind = "") {
  return el("span", `tag ${kind}`.trim(), text);
}

export function note(...children) {
  return el("p", "note", ...children);
}

export function code(text) {
  return el("code", "", text);
}

export function stat(label, value) {
  return el("div", "", el("dt", "", label), el("dd", "", value));
}

export function hashOf(page, run, folder) {
  return ["#", page, run && encodeURIComponent(run), folder].filter(Boolean).join("/");
}

export function plural(count, noun, nouns = `${noun}s`) {
  return `${count} ${count === 1 ? noun : nouns}`;
}
