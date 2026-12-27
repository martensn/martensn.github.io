// Ranking shared by the web page and the command-line quality test.
// No page code here, so both always rank results in exactly the same way.
(function (root) {
  // Common words that say nothing about the topic
  const STOP = new Set(("a an and are as at be been but by can could did do does for from had has have he her him his how i if in into is it its " +
    "may me more most my no nor not of on or our shall she should so some such than that the their them then there these they this those to " +
    "too us was we were what when where which who whom why will with would you your about say says said think thinks thought view views " +
    "believe believes teach teaches writing writings author").split(" "));

  // Light stemming so "sanctify" and "sanctification", or "prayer" and "prayers", can meet
  function stem(w) {
    const rules = [[/ification$/, "ify"], [/ies$/, "y"], [/(ss|x|ch|sh)es$/, "$1"], [/([^s])s$/, "$1"],
      [/ified$/, "ify"], [/ation$/, "at"], [/(..[^e])ed$/, "$1"], [/(...)ing$/, "$1"], [/(...)ment$/, "$1"], [/(...)e$/, "$1"]];
    for (const [a, b] of rules) if (w.length > 4 && a.test(w)) w = w.replace(a, b);
    return w;
  }
  const tokens = s => (s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").match(/[a-z0-9]+/g) || [])
    .filter(w => !STOP.has(w)).map(stem);

  // "What would John Calvin think about AI?" -> "AI"
  function cleanQuery(q) {
    const s = q.trim().replace(/\?+$/, "");
    const m = s.match(/^(?:what|how) (?:would|did|does|do|might|could|is|was) .*?\b(?:think|thought|say|said|teach|believe|feel|write|view|teaching|views?)s?(?: (?:about|of|on|regarding|concerning))\s+(.+)$/i);
    return m ? m[1] : s;
  }

  // Build the search structures for one text from its data files
  function prepare(id, body, vectors, dims) {
    const passages = body.passages.map(([s, a, b, page]) => ({ s, a, b, page }));
    const postings = new Map(), lengths = [];
    passages.forEach((p, i) => {
      const sec = body.sections[p.s], heads = body.heads[sec[1]];
      const words = tokens(sec[3].slice(p.a, p.b) + " " + (heads.length ? heads[heads.length - 1][2] : ""));
      lengths.push(words.length);
      const tf = new Map();
      for (const w of words) tf.set(w, (tf.get(w) || 0) + 1);
      for (const [w, n] of tf) { if (!postings.has(w)) postings.set(w, []); postings.get(w).push([i, n]); }
    });
    return { id, body, passages, vectors, dims, postings, lengths };
  }

  // Keyword score (BM25) over all chosen texts together
  function keyword(texts, query) {
    const terms = [...new Set(tokens(query))], N = texts.reduce((n, t) => n + t.passages.length, 0);
    const avg = texts.reduce((n, t) => n + t.lengths.reduce((a, b) => a + b, 0), 0) / N;
    const scores = new Map();
    for (const w of terms) {
      const df = texts.reduce((n, t) => n + (t.postings.get(w) || []).length, 0);
      if (!df) continue;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      texts.forEach((t, ti) => {
        for (const [i, n] of t.postings.get(w) || []) {
          const k = ti + ":" + i, s = idf * n * 2.2 / (n + 1.2 * (0.25 + 0.75 * t.lengths[i] / avg));
          scores.set(k, (scores.get(k) || 0) + s);
        }
      });
    }
    return [...scores].sort((a, b) => b[1] - a[1]);
  }

  // Meaning score: similarity between the query vector and each passage vector
  function meaning(texts, qv) {
    const out = [];
    texts.forEach((t, ti) => {
      const { vectors: v, dims: d } = t;
      for (let i = 0; i < t.passages.length; i++) {
        let dot = 0, len = 0;
        for (let j = 0, o = i * d; j < d; j++, o++) { dot += v[o] * qv[j]; len += v[o] * v[o]; }
        out.push([ti + ":" + i, dot / Math.sqrt(len)]);
      }
    });
    return out.sort((a, b) => b[1] - a[1]);
  }

  // Passages containing the query word for word. Only for four or more words, so that
  // quotations come first without disturbing ordinary topics like "image of God".
  const plain = s => " " + (s.toLowerCase().replace(/[’']/g, "").match(/[\p{L}\p{N}]+/gu) || []).join(" ") + " ";
  function quoted(texts, q) {
    const want = plain(q), out = new Set();
    if (want.trim().split(" ").length < 4) return out;
    texts.forEach((t, ti) => t.passages.forEach((p, i) => {
      if (plain(t.body.sections[p.s][3].slice(p.a, p.b)).includes(want)) out.add(ti + ":" + i);
    }));
    return out;
  }

  // Combine both rankings, then keep only the best passage from each section.
  // qv may be null: while the model is still loading, keywords are used alone.
  function search(texts, query, qv, limit) {
    const q = cleanQuery(query), fused = new Map();
    const add = (list, weight) => list.slice(0, 200).forEach(([k], r) => fused.set(k, (fused.get(k) || 0) + weight / (60 + r)));
    // Books under copyright come without their words, so only meaning can find them. It then
    // counts double, or they could never rank beside texts that score on both lists.
    const bare = texts.map(t => !!t.body.locations_only), none = { passages: [], postings: new Map(), lengths: [] };
    add(keyword(qv ? texts.map((t, ti) => bare[ti] ? none : t) : texts, q), 1);
    if (qv) meaning(texts, qv).slice(0, 200).forEach(([k], r) =>
      fused.set(k, (fused.get(k) || 0) + (bare[parseInt(k)] ? 2 : 1) / (60 + r)));
    for (const k of quoted(texts, q)) fused.set(k, (fused.get(k) || 0) + 1);   // 1 outranks any combined score
    const seen = new Set(), out = [];
    for (const [k, score] of [...fused].sort((a, b) => b[1] - a[1])) {
      const [ti, i] = k.split(":").map(Number), t = texts[ti], p = t.passages[i], sk = ti + ":" + p.s;
      if (seen.has(sk)) continue;
      seen.add(sk);
      const sec = t.body.sections[p.s];
      out.push({ text: t.id, section: sec[0], index: p.s, a: p.a, b: p.b, page: p.page, file: sec[2], heads: t.body.heads[sec[1]], score });
      if (out.length >= limit) break;
    }
    return out;
  }

  root.Rank = { cleanQuery, prepare, search, tokens };
})(typeof globalThis !== "undefined" ? globalThis : this);
