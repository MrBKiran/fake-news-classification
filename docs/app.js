const EXAMPLES = ["The city did not raise the library budget by 12 percent.", "The new bridge cost more than any other in the state.",
  "The mayor voted to cut jobs at the water plant."];

loadData().then((m) => {
  const pct = (v) => Math.round(v * 100) + "%";
  const box = el("textarea", { rows: 4, maxlength: 2000, oninput: () => render(),
    style: "display:block;width:100%;margin-top:4px;padding:8px 10px;font:inherit;color:inherit;background:var(--field);border:1px solid var(--line);border-radius:8px;resize:vertical" });
  box.value = EXAMPLES[0];
  $(".controls").append(el("label", {}, "A short claim in English", box), el("p", { class: "small muted" }, "What you type stays in your browser."),
    el("h3", {}, "Invented examples"),
    el("div", { class: "row" }, EXAMPLES.map((t) => el("button", { type: "button", style: "text-align:left;font-weight:400", onclick: () => { box.value = t; render(); } }, t))));

  function render() {
    const r = Liar.predict(m, box.value);
    if (!r.label) return $("#result").replaceChildren(el("h2", {}, "Not enough known words to say anything"));
    const close = r.status !== "answered", biggest = Math.max(...r.terms.map((t) => Math.abs(t.push)), 1e-9);
    $("#result").replaceChildren(
      el("p", { class: "muted" }, close ? "Too close to call. The nearest rating is" : "The wording most resembles claims rated"),
      el("div", { class: "figure" }, r.label),
      el("p", { style: "margin-top:12px" }, `Runner-up: ${r.runner_up}. `, el("strong", {}, "This says nothing about whether the claim is true."), " The model has seen no evidence and is wrong about three times out of four."),
      el("h3", {}, "Words that pushed towards or away from this rating"),
      table(["Words", "Push"], r.terms.map((t) => [t.term, el("span", {},
        el("span", { class: "bar", style: `display:inline-block;height:10px;border-radius:3px;margin-right:8px;width:${(Math.abs(t.push) / biggest) * 120}px;background:${t.push > 0 ? "var(--accent)" : "var(--s2)"}` }),
        t.push > 0 ? "towards" : "away")])));
  }

  const line = (name, r) => [name, pct(r.accuracy), r.macro_f1.toFixed(3)];
  const most = Math.max(...m.test.confusion.flat());
  $("#evidence").append(el("h2", {}, "How well it works"),
    el("p", {}, "Not very well, and that is the point: wording alone reveals little about truth."),
    table(["Test", "Correct", "Macro-F1"], [line(`Always answer "${m.baseline.label}"`, m.baseline),
      line(`Official test, ${m.test.rows.toLocaleString("en-US")} claims`, m.test), line("Speakers never seen in training", m.unseen)]),
    el("h3", {}, "Which ratings get mixed up"),
    el("p", { class: "small muted" }, "Rows are the real rating, columns are the model's answer, on the official test."),
    table(["", ...m.labels], m.test.confusion.map((row, i) => [el("strong", {}, m.labels[i]), ...row.map((n) =>
      el("span", { style: `display:block;padding:4px 8px;border-radius:6px;background:color-mix(in srgb,var(--accent) ${Math.round((n / most) * 45)}%,transparent)` }, n))])),
    el("h3", {}, "Strongest words for each rating"),
    table(["Rating", "Words"], m.labels.map((l) => [l, m.top_terms[l].join(", ")])),
    el("p", { style: "margin-top:12px" }, "These are mostly topics and names. The model learned who and what gets rated, not what is true."));
  render();
});
