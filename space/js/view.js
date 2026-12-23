// Small helpers for what is on the page. All text goes in as text, never as HTML.
export const $ = (id) => document.getElementById(id);

const SOURCES = {
  model: "Written by the model",
  "model+copy": "Written by the model, copying a word you used",
  saved: "Looked up in what you told it, not learned",
  fixed: "Hand-written reply, not from the model",
};

export function el(tag, { text, className, ...rest } = {}, ...children) {
  const node = Object.assign(document.createElement(tag), rest);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  node.append(...children);
  return node;
}

function add(node) { const log = $("log"); log.append(node); log.scrollTop = log.scrollHeight; return node; }

export const showYou = (text) => add(el("p", { className: "you", text }));
export const showEvent = (text) => add(el("p", { className: "event", text }));
export const showThinking = () => add(el("div", { className: "carbon thinking", ariaHidden: "true" }, el("q")));
export const showCarbon = (text, source, learned = false) =>
  add(el("div", { className: learned ? "carbon learned" : "carbon" }, el("q", { text: text || "(silence)" }), el("small", { text: learned || SOURCES[source] })));

export function setProgress(bar, share) { bar.value = share; }
