// TF-IDF and linear model exported by src/liar/export.py
const Liar = (() => {
  const index = new WeakMap();
  function vector(m, text) {
    if (!index.has(m)) index.set(m, new Map(m.terms.map((t, i) => [t, i])));
    const words = text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [], counts = new Map();
    const add = (t) => { const i = index.get(m).get(t); if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1); };
    words.forEach((w, i) => { add(w); if (i) add(words[i - 1] + " " + w); });
    const v = [...counts].map(([i, n]) => [i, (1 + Math.log(n)) * m.idf[i]]);
    const length = Math.hypot(...v.map(([, x]) => x));
    return v.map(([i, x]) => [i, x / length]);
  }
  function predict(m, text) {
    const v = vector(m, text);
    if (!v.length) return { status: "insufficient text", label: null, runner_up: null, margin: null, terms: [] };
    const scores = m.intercept.map((b, c) => v.reduce((s, [i, x]) => s + x * m.weights[i][c] / 1e6, b));
    const order = scores.map((_, c) => c).sort((a, b) => scores[b] - scores[a]);
    const [first, second] = order, margin = scores[first] - scores[second];
    const terms = v.map(([i, x]) => ({ term: m.terms[i], push: x * m.weights[i][first] / 1e6 }))
      .sort((a, b) => Math.abs(b.push) - Math.abs(a.push)).slice(0, 8);
    return { status: margin >= m.min_margin ? "answered" : "too close to call", label: m.classes[first], runner_up: m.classes[second], margin, terms };
  }
  return { predict };
})();
if (typeof module !== "undefined") module.exports = Liar;
