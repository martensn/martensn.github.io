// Theology search: everything runs in the visitor's browser. Queries are not sent anywhere.
const LIB = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const $ = id => document.getElementById(id);
const PAGE_SIZE = 10;

let listing;                 // data/texts.json: the texts in the drop-down
const loaded = new Map();    // text id -> promise of its prepared search data
let modelPromise = null;     // the embedding model, downloaded once on first search
let modelReady = false;
let run = 0;                 // increases with every search, so late results are discarded

// ---------- loading ----------
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

function loadText(id) {
  if (!loaded.has(id)) {
    const t = listing.texts.find(t => t.id === id);
    const job = Promise.all([
      getJSON(`data/${id}/text.json?v=${t.version}`),
      fetch(`data/${id}/vectors.bin?v=${t.version}`).then(r => {
        if (!r.ok) throw new Error(`vectors: ${r.status}`);
        return r.arrayBuffer();
      }),
    ]).then(([body, bin]) => Rank.prepare(id, body, new Int8Array(bin), listing.model.dims));
    job.catch(() => loaded.delete(id));   // allow a retry after a network failure
    loaded.set(id, job);
  }
  return loaded.get(id);
}

function loadModel() {
  if (!modelPromise) {
    modelPromise = import(LIB).then(({ pipeline }) =>
      pipeline("feature-extraction", listing.model.repo, {
        revision: listing.model.revision, dtype: "q8", device: "wasm",
        progress_callback: p => {
          if (!modelReady && p.status === "progress" && /\.onnx$/.test(p.file) && p.total)
            modelNote(p.loaded >= p.total ? "Keyword matches shown. Starting meaning-based search…" : `Keyword matches shown. Loading meaning-based search (${Math.round(100 * p.loaded / p.total)}% of ${Math.round(p.total / 1e6)} MB, first visit only)…`);
        },
      })).then(m => { modelReady = true; return m; });
    modelPromise.catch(() => { modelPromise = null; });
  }
  return modelPromise;
}
let modelNote = () => {};

async function embed(query) {
  const model = await loadModel();
  const out = await model(listing.model.query_prefix + Rank.cleanQuery(query), { pooling: "cls", normalize: true });
  return out.data;
}

// ---------- helpers ----------
function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}
const meta = id => listing.texts.find(t => t.id === id);
const params = () => new URLSearchParams(location.hash.slice(1));
const link = o => "#" + new URLSearchParams(Object.entries(o).filter(([, v]) => v !== "" && v != null));
const headName = h => `${h[0][0].toUpperCase()}${h[0].slice(1)} ${h[1]}`;   // "Chapter 7"
const headLine = heads => heads.filter(h => h[2]).slice(-1).map(h => h[2]).join("");
const whereLine = parts => {   // nothing at all if a text has neither chapter titles nor pages
  const s = parts.filter(Boolean).join(" · ");
  return s ? el("p", { className: "where", textContent: s }) : "";
};
const pageLabel = (t, file, page) => page ? `p. ${page} (${t.page_labels[file]})` : "";

function citation(t, section, file, page) {
  const p = page ? `, ${pageLabel(t, file, page)}` : "";
  return `${t.author}, ${t.title}, ${t.translator ? `trans. ${t.translator}, ` : ""}${section}${p}`;
}

function copyButton(text) {
  const b = el("button", { type: "button", className: "copy", textContent: "Copy citation" });
  b.onclick = async () => {
    try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; }
    catch { b.textContent = "Couldn’t copy"; }
    setTimeout(() => { b.textContent = "Copy citation"; }, 1500);
  };
  return b;
}

// Bold the query's words where they appear
function marked(text, query) {
  const want = new Set(Rank.tokens(Rank.cleanQuery(query))), frag = document.createDocumentFragment();
  for (const part of text.split(/([\p{L}\p{N}]+)/u)) {
    const [t] = Rank.tokens(part);
    frag.append(t && want.has(t) ? el("mark", { textContent: part }) : part);
  }
  return frag;
}

// ---------- search view ----------
function showResults(hits, texts, query, limit) {
  const list = $("results");
  list.replaceChildren(...hits.slice(0, limit).map(h => {
    const t = meta(h.text), body = texts.find(x => x.id === h.text).body;
    const passage = body.sections[h.index][3].slice(h.a, h.b);
    const href = link({ read: h.text, s: h.section, a: h.a, b: h.b, q: query, text: $("text").value });
    const name = [`${t.author}, `, el("em", { textContent: t.short_title }), `${t.sep || ""} ${h.section}`];
    if (t.locations_only) return el("li", {},   // under copyright: say where to look, not what it says
      el("span", { className: "cite" }, ...name),
      whereLine([headLine(h.heads), pageLabel(t, h.file, h.page)]),
      el("p", { className: "where", textContent: `Location only: look it up in the book. ${t.edition}.` }),
      copyButton(citation(t, h.section, h.file, h.page)));
    return el("li", {},
      el("a", { className: "cite", href }, ...name),
      whereLine([headLine(h.heads), pageLabel(t, h.file, h.page)]),
      el("p", { className: "excerpt" }, h.a > 0 ? "… " : "", marked(passage, query), h.b < body.sections[h.index][3].length ? " …" : ""),
      copyButton(citation(t, h.section, h.file, h.page)));
  }));
  $("more").hidden = hits.length <= limit;
  $("more").onclick = () => showResults(hits, texts, query, limit + PAGE_SIZE);
}

async function search(query, textId) {
  const me = ++run, status = m => { if (me === run) $("status").textContent = m; };
  modelNote = status;
  $("results").replaceChildren(); $("more").hidden = true;
  if (!query) return status("");
  status("Loading text…");
  const ids = textId ? [textId] : listing.texts.map(t => t.id);
  let texts;
  try { texts = await Promise.all(ids.map(loadText)); }
  catch { return status("The text didn’t load. Check your connection and search again."); }
  if (me !== run) return;

  // Show keyword matches straight away if the model isn't ready yet
  if (!modelReady) {
    showResults(Rank.search(texts, query, null, 50), texts, query, PAGE_SIZE);
    status("Keyword matches shown. Loading meaning-based search…");
  }
  try {
    const qv = await embed(query);
    if (me !== run) return;
    showResults(Rank.search(texts, query, qv, 50), texts, query, PAGE_SIZE);
    status("Most relevant sections first");
  } catch (e) {
    console.error(e);
    status($("results").children.length
      ? "Showing keyword matches only: meaning-based search couldn’t load."
      : "No keyword matches, and meaning-based search couldn’t load. Try again, or use different words.");
  }
}

// ---------- section reader ----------
async function read(p) {
  const me = ++run, box = $("reader"), id = p.get("read"), t = meta(id);
  const back = link({ q: p.get("q"), text: p.get("text") });
  const fail = m => box.replaceChildren(el("p", { textContent: m }), el("p", {}, el("a", { href: back || "#", textContent: "Back to search" })));
  if (!t) return fail("That text isn’t in this library.");
  if (t.locations_only) return fail("This book is under copyright, so only locations are given. Look the section up in the book.");
  box.replaceChildren(el("p", { className: "fields-line", textContent: "Loading text…" }));
  let body;
  try { ({ body } = await loadText(id)); } catch { return fail("The text didn’t load. Check your connection and reload."); }
  if (me !== run) return;
  const i = body.sections.findIndex(s => s[0] === p.get("s"));
  if (i < 0) return fail(`There is no section ${p.get("s")} in this text.`);
  const [name, head, file, text] = body.sections[i];
  const a = Number(p.get("a")) || 0, b = Number(p.get("b")) || 0;
  const hit = body.passages.find(x => x[0] === i && x[1] === a) || body.passages.find(x => x[0] === i);

  // Paragraphs, with the matching passage shaded
  const full = el("div", { className: "full" });
  let at = 0;
  for (const para of text.split("\n\n")) {
    const lo = Math.max(a - at, 0), hi = Math.min(b - at, para.length), e = el("p");
    if (b && hi > lo) e.append(para.slice(0, lo), el("span", { className: "hit", textContent: para.slice(lo, hi) }), para.slice(hi));
    else e.append(para);
    full.append(e);
    at += para.length + 2;
  }
  const step = (j, label) => body.sections[j]
    ? el("a", { href: link({ read: id, s: body.sections[j][0], q: p.get("q"), text: p.get("text") }), textContent: label(body.sections[j][0]) }) : el("span");
  box.replaceChildren(
    el("nav", { className: "reader-nav" }, step(i - 1, s => `← ${s}`), el("a", { href: back, textContent: "Back to search" }), step(i + 1, s => `${s} →`)),
    el("h1", { className: "section-label" }, `${t.author}, `, el("em", { textContent: t.short_title }), `${t.sep || ""} ${name}`),
    ...(body.heads[head].some(h => h[2]) ? body.heads[head].map(h => whereLine([headName(h) + (h[2] ? `: ${h[2]}` : "")]))
      : [whereLine([body.heads[head].map(headName).join(", ")])]),
    whereLine([pageLabel(t, file, hit && hit[3])]),
    full,
    copyButton(citation(t, name, file, hit && hit[3])),
    el("p", { className: "source" }, `Translated by ${t.translator}. ${t.edition}. ${t.rights}. `, el("a", { href: t.source_url, textContent: "Source" })));
  const mark = box.querySelector(".hit");
  if (mark && a > 0) mark.scrollIntoView({ block: "center" }); else scrollTo(0, 0);
}

// ---------- the address bar holds the state, so searches and sections can be bookmarked ----------
let lastSearch = null, searchScroll = 0;
function route() {
  const p = params(), reading = p.has("read");
  if (reading && !$("search-view").hidden) searchScroll = scrollY;
  $("search-view").hidden = reading;
  $("reader").hidden = !reading;
  if (reading) return read(p);
  const q = p.get("q") || "", text = meta(p.get("text")) ? p.get("text") : "", state = JSON.stringify([q, text]);
  $("q").value = q;
  $("text").value = text;
  // Returning from a section: keep the results and the scroll position
  if (state === lastSearch && $("results").children.length && /relevant/.test($("status").textContent)) return scrollTo(0, searchScroll);
  lastSearch = state;
  search(q, text);
}

function submit() {
  const next = link({ q: $("q").value.trim(), text: $("text").value });
  if (next === location.hash || (next === "#" && !location.hash)) { lastSearch = null; route(); }
  else location.hash = next;
}

try {
  listing = await getJSON("data/texts.json?t=" + Date.now());
  for (const t of listing.texts) $("text").append(el("option", { value: t.id, textContent: `${t.author}, ${t.short_title}` }));
  $("form").onsubmit = e => { e.preventDefault(); submit(); };
  $("text").onchange = submit;
  addEventListener("hashchange", route);
  route();
} catch (e) {
  console.error(e);
  $("status").textContent = "The library didn’t load. Reload the page to try again.";
}
