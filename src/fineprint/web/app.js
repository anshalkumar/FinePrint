// FinePrint demo. Plain JavaScript, no build step.
// Every text that comes from a document or from the API is inserted as text, never as markup.
{
  const $ = (selector, root = document) => root.querySelector(selector);

  /** Create an element: el("p", {class: "small"}, "text", child, ...) */
  function el(name, attributes = {}, ...children) {
    const node = document.createElement(name);
    for (const [key, value] of Object.entries(attributes)) {
      if (value === null || value === undefined || value === false) continue;
      if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    node.append(...children.flat().filter((child) => child !== null && child !== undefined));
    return node;
  }

  function svg(name, attributes = {}, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    node.append(...children);
    return node;
  }

  const number = new Intl.NumberFormat("en");
  const percent = (value, digits = 0) => `${(100 * value).toFixed(digits)}%`;
  const day = (iso) =>
    new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", {
      day: "numeric",
      month: "short",
      year: "numeric",
      timeZone: "UTC",
    });
  const plural = (count, word) => `${number.format(count)} ${word}${count === 1 ? "" : "s"}`;

  // ---------------------------------------------------------------------------------------------
  // One edit, drawn as a lawyer's redline
  // ---------------------------------------------------------------------------------------------

  const TAGS = { same: "span", ins: "ins", del: "del" };
  const AI_NOTES = {
    permits: "Allows AI training",
    denies: "Rules out AI training",
    choice: "Offers a choice about AI training",
    restricts: "Forbids others to train AI on it",
  };

  function redline(spans) {
    // The space after a changed word stays outside its underline.
    const parts = spans.flatMap(([op, text]) => [el(TAGS[op], {}, text.trimEnd()), /\s$/.test(text) ? " " : ""]);
    return el("span", { class: "body" }, parts);
  }

  function editRow(edit, limits) {
    const hot = edit.material >= limits.material;
    const kinds = { added: "New clause", removed: "Deleted clause", modified: "Changed wording" };
    const where = [kinds[edit.kind], edit.heading].filter(Boolean).join(" in ");
    const tags = edit.topics.map((topic) => el("span", { class: "badge" }, topic));
    for (const note of edit.ai) tags.push(el("span", { class: "badge" }, AI_NOTES[note]));
    return el(
      "article",
      { class: hot ? "edit hot" : "edit" },
      el("div", { class: "score" }, percent(edit.material), el("small", {}, "material")),
      el(
        "div",
        {},
        el("div", { class: "where" }, where),
        el(
          "div",
          { class: "clause" },
          edit.lead_in ? el("span", { class: "muted" }, `${edit.lead_in} `) : null,
          redline(edit.spans),
        ),
        tags.length ? el("div", { class: "tags" }, tags) : null,
      ),
    );
  }

  /**
   * The edits that change the meaning, those that might, and the others behind a click.
   * `counts` holds the size of each group, which can be larger than the edits that are listed.
   */
  function editList(edits, limits, counts) {
    const group = (from, below) => edits.filter((edit) => edit.material >= from && edit.material < below);
    const rows = (group, count) => [
      ...group.map((edit) => editRow(edit, limits)),
      count > group.length
        ? el("p", { class: "muted small more" }, `${number.format(count - group.length)} more not shown here.`)
        : null,
    ];
    const kept = counts.total - counts.material - counts.possible;
    const nodes = rows(group(limits.material, Infinity), counts.material);
    if (!counts.material) nodes.push(el("p", { class: "muted" }, "No edit here clearly changes a right, a duty or a data practice."));
    if (counts.possible) {
      const verb = counts.possible === 1 ? "This edit" : "These edits";
      nodes.push(el("h4", {}, `${verb} might change the meaning`), ...rows(group(limits.possible, limits.material), counts.possible));
    }
    if (kept) {
      nodes.push(
        el(
          "details",
          { class: "rest" },
          el("summary", {}, `${plural(kept, "edit")} that ${kept === 1 ? "keeps" : "keep"} the meaning`),
          rows(group(-1, limits.possible), kept),
        ),
      );
    }
    return el("div", { class: "edits" }, nodes);
  }

  // ---------------------------------------------------------------------------------------------
  // Lead: one real update. The edits that keep the meaning are drawn as grey words.
  // ---------------------------------------------------------------------------------------------

  function lead({ figures, example }) {
    $("#figures").append(...figures.map(([value, label]) => el("div", {}, el("dt", {}, label), el("dd", {}, value))));
    const grey = (lengths) =>
      el("div", { class: "noise", "aria-hidden": "true" }, lengths.map((length) => el("i", { style: `width:${6 * length}px` })));
    $("#paper").append(
      el(
        "header",
        {},
        el("b", {}, `${example.service}, ${example.type}`),
        el("span", {}, `${day(example.date)}, ${plural(example.total, "edit")}`),
      ),
      ...example.lines.map((line) =>
        line.words ? grey(line.words) : el("p", { class: "clause hit" }, redline(line.spans)),
      ),
      el("p", { class: "small" }, example.note),
    );
  }

  // ---------------------------------------------------------------------------------------------
  // Explorer
  // ---------------------------------------------------------------------------------------------

  function explorer({ limits, docs }) {
    const list = $("#docs");
    const search = $("#find");
    const sheet = $("#sheet");
    let current = null;

    function meter(update) {
      const bar = el("span", { class: "meter", "aria-hidden": "true" });
      if (update.material) bar.append(el("i", { class: "hot", style: `flex-grow:${update.material}` }));
      const others = update.total - update.material;
      if (others) bar.append(el("i", { style: `flex-grow:${others}` }));
      return bar;
    }

    function show(doc) {
      current = doc.id;
      const rows = doc.updates.map((update, index) => {
        const holder = el("div", { class: "update" });
        const label = `${update.material} of ${plural(update.total, "edit")}`;
        const open = () => {
          const old = $(".edits", holder);
          button.setAttribute("aria-expanded", String(!old));
          if (old) old.remove();
          else holder.append(editList(update.edits, limits, update));
        };
        const button = el(
          "button",
          { type: "button", "aria-expanded": "false", onclick: open },
          el("b", {}, day(update.date)),
          meter(update),
          el(
            "span",
            { class: "small count" },
            update.silent ? el("span", { class: "badge silent" }, "Date not changed") : null,
            ` ${label}`,
          ),
        );
        holder.append(button);
        if (index === doc.open) open();
        return holder;
      });
      sheet.replaceChildren(
        el(
          "header",
          {},
          el("h3", {}, `${doc.service}, ${doc.type}`),
          el(
            "p",
            { class: "muted small" },
            `${plural(doc.versions, "recorded version")} from ${day(doc.first)} to ${day(doc.last)}, ` +
              `which come down to ${plural(doc.updates_total, "lasting update")}.` +
              (doc.updates_total > doc.updates.length ? ` The latest ${doc.updates.length} are listed.` : ""),
          ),
          el(
            "p",
            { class: "small" },
            "The yellow part of a bar is the share of edits that change what the text means.",
          ),
        ),
        el("div", { class: "updates" }, rows),
      );
      for (const button of list.children) {
        button.setAttribute("aria-current", String(button.dataset.id === current));
      }
    }

    function fill() {
      const query = search.value.trim().toLowerCase();
      const found = docs.filter((doc) => `${doc.service} ${doc.type}`.toLowerCase().includes(query));
      list.replaceChildren(
        ...found.map((doc) =>
          el(
            "button",
            { type: "button", "data-id": doc.id, "aria-current": String(doc.id === current), onclick: () => show(doc) },
            el("span", {}, el("b", {}, doc.service), el("br"), el("span", { class: "muted" }, doc.type)),
            el("span", { class: "muted" }, number.format(doc.updates_total)),
          ),
        ),
      );
      if (!found.length) list.append(el("p", { class: "muted small" }, "No document matches."));
    }

    search.addEventListener("input", fill);
    fill();
    show(docs.find((doc) => doc.start) ?? docs[0]);
  }

  // ---------------------------------------------------------------------------------------------
  // Tooltip and charts
  // ---------------------------------------------------------------------------------------------

  const tip = $("#tip");
  function showTip(event, rows, title) {
    tip.replaceChildren(
      el("b", {}, title),
      ...rows.map(([color, value, label]) =>
        el("div", {}, color ? el("i", { style: `background:${color}` }) : null, el("b", {}, value), label),
      ),
    );
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    const x = Math.min(event.clientX + 14, innerWidth - box.width - 8);
    const y = event.clientY + 18 + box.height > innerHeight ? event.clientY - box.height - 12 : event.clientY + 18;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }
  const hideTip = () => (tip.hidden = true);

  function dataTable(head, rows) {
    return el(
      "details",
      { class: "table" },
      el("summary", {}, "Show the numbers"),
      el(
        "div",
        { class: "scroll" },
        el(
          "table",
          {},
          el("thead", {}, el("tr", {}, head.map((cell) => el("th", {}, cell)))),
          el("tbody", {}, rows.map((row) => el("tr", {}, row.map((cell) => el("td", {}, String(cell)))))),
        ),
      ),
    );
  }

  /** Lines over time on one shared percentage axis, each named at its end. */
  function lineChart(holder, { dates, series, ticks }) {
    const top = ticks.at(-1);
    const plot = svg("svg", { role: "img", "aria-label": holder.dataset.label });
    const draw = () => {
      const width = plot.clientWidth || 600;
      const height = Math.min(360, Math.max(240, width * 0.42));
      const right = width > 620 ? 210 : 16;
      const area = { left: 40, right: width - right, top: 14, bottom: height - 28 };
      const x = (index) => area.left + ((area.right - area.left) * index) / (dates.length - 1);
      const y = (value) => area.bottom - ((area.bottom - area.top) * value) / top;
      plot.setAttribute("viewBox", `0 0 ${width} ${height}`);
      plot.style.height = `${height}px`;
      const nodes = [];
      for (const value of ticks) {
        nodes.push(
          svg("line", { x1: area.left, x2: area.right, y1: y(value), y2: y(value), stroke: "var(--line)" }),
          svg("text", { x: area.left - 8, y: y(value) + 4, "text-anchor": "end" }, percent(value)),
        );
      }
      dates.forEach((date, index) => {
        if (date.endsWith("-01") || index === 0) {
          const year = date.slice(0, 4);
          if (index === 0 && dates[1].slice(0, 4) !== year) return;
          nodes.push(svg("text", { x: x(index), y: height - 8, "text-anchor": "middle" }, year));
        }
      });
      const ends = series.map((line) => ({ line, at: y(line.values.at(-1)) })).sort((a, b) => a.at - b.at);
      ends.forEach((end, index) => {
        if (index && end.at - ends[index - 1].at < 36) end.at = ends[index - 1].at + 36;
      });
      for (const line of series) {
        const path = line.values.map((value, index) => `${index ? "L" : "M"}${x(index)},${y(value)}`).join("");
        nodes.push(
          svg("path", { d: path, fill: "none", stroke: line.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }),
          svg("circle", { cx: area.right, cy: y(line.values.at(-1)), r: 5, fill: line.color, stroke: "var(--bg)", "stroke-width": 2 }),
        );
      }
      if (right > 100) {
        for (const { line, at } of ends) {
          nodes.push(
            svg("text", { x: area.right + 12, y: at + 1, class: "strong" }, percent(line.values.at(-1))),
            svg("text", { x: area.right + 12, y: at + 17 }, line.short),
          );
        }
      }
      const cross = svg("line", { y1: area.top, y2: area.bottom, stroke: "var(--ink)", "stroke-width": 1, visibility: "hidden" });
      const target = svg("rect", { x: area.left, y: 0, width: area.right - area.left, height, fill: "transparent" });
      target.addEventListener("pointermove", (event) => {
        const box = plot.getBoundingClientRect();
        const place = ((event.clientX - box.left - area.left) / (area.right - area.left)) * (dates.length - 1);
        const index = Math.min(dates.length - 1, Math.max(0, Math.round(place)));
        cross.setAttribute("x1", x(index));
        cross.setAttribute("x2", x(index));
        cross.setAttribute("visibility", "visible");
        const rows = series.map((line) => [line.color, percent(line.values[index]), line.name]);
        const [year, month] = dates[index].split("-");
        showTip(event, rows, `${["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][month - 1]} ${year}`);
      });
      target.addEventListener("pointerleave", () => {
        cross.setAttribute("visibility", "hidden");
        hideTip();
      });
      plot.replaceChildren(...nodes, cross, target);
    };
    const legend = el(
      "div",
      { class: "legend" },
      series.map((line) => el("span", {}, el("i", { style: `background:${line.color}` }), line.name)),
    );
    holder.append(
      legend,
      plot,
      dataTable(
        ["Month", ...series.map((line) => line.name)],
        dates.map((date, index) => [date, ...series.map((line) => percent(line.values[index], 1))]),
      ),
    );
    const watcher = new ResizeObserver(draw);
    watcher.observe(plot);
  }

  /** One clause per company, so that a reader can check the lines above. */
  function quoteLists(holder, groups) {
    const month = (text) => day(`${text}-01`).replace(/^1 /, "");
    const quote = (row) =>
      el(
        "li",
        {},
        el("div", { class: "small" }, el("b", {}, row.service), el("span", { class: "muted" }, ` ${row.type}. First such clause in ${month(row.since)}.`)),
        el("p", { class: "clause" }, row.lead_in ? el("span", { class: "muted" }, `${row.lead_in} `) : null, row.text),
      );
    holder.append(
      el("h4", {}, "Read the clauses behind the lines"),
      ...groups.map((group) =>
        el(
          "details",
          { class: "rest" },
          el("summary", {}, `${group.name} (${group.rows.length} companies)`),
          el("ul", { class: "quotes" }, group.rows.map(quote)),
        ),
      ),
    );
  }

  /** Horizontal bars from zero, with an optional confidence range. */
  function barChart(holder, { rows, format, table, limit = 1 }) {
    const bars = rows.map((row) => {
      const width = (100 * row.value) / limit;
      const track = el("div", { class: "track" }, el("div", { class: "fill", style: `width:${width}%` }));
      let end = width;
      if (row.low !== undefined) {
        const [low, high] = [(100 * row.low) / limit, (100 * row.high) / limit];
        const inside = (100 * (width - low)) / (high - low); // the part drawn over the bar
        track.append(el("div", { class: "range", style: `left:${low}%;width:${high - low}%;--inside:${inside}%` }));
        end = Math.max(end, high);
      }
      track.append(el("div", { class: "value", style: `left:${end}%` }, format(row.value)));
      const bar = el("div", { class: row.ours ? "bar ours" : "bar", tabindex: "0" }, el("div", {}, row.name), track);
      const rowsShown = [[null, format(row.value), row.unit ?? ""]];
      if (row.low !== undefined) rowsShown.push([null, `${format(row.low)} to ${format(row.high)}`, "95% range"]);
      if (row.note) rowsShown.push([null, "", row.note]);
      bar.addEventListener("pointermove", (event) => showTip(event, rowsShown, row.name));
      bar.addEventListener("pointerleave", hideTip);
      bar.addEventListener("blur", hideTip);
      bar.addEventListener("focus", () => {
        const box = bar.getBoundingClientRect();
        showTip({ clientX: box.left + box.width / 3, clientY: box.bottom }, rowsShown, row.name);
      });
      return bar;
    });
    holder.append(el("div", { class: "bars" }, bars));
    if (table) holder.append(dataTable(table.head, table.rows));
  }

  // ---------------------------------------------------------------------------------------------
  // Compare your own texts: with the Python server, or on the public site inside this page
  // ---------------------------------------------------------------------------------------------

  async function askServer(texts) {
    const answer = await fetch("api/diff", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(texts),
    });
    if (!answer.ok) throw new Error(`The server answered with status ${answer.status}.`);
    return answer.json();
  }

  /** Runs the whole package in a worker. The first call downloads it, the later ones do not. */
  let worker = null;
  const waiting = new Map();
  function inWorker(task, payload, onProgress) {
    if (!worker) {
      worker = new Worker("worker.js", { type: "module" });
      worker.onmessage = ({ data }) => {
        const call = waiting.get(data.id);
        if (data.progress) return call.onProgress(data.progress);
        waiting.delete(data.id);
        if (data.error) call.reject(new Error(data.error));
        else call.resolve(data.result);
      };
      worker.onerror = (event) => {
        worker.terminate();
        worker = null;
        const error = new Error(event.message || "This browser could not start the model.");
        for (const call of waiting.values()) call.reject(error);
        waiting.clear();
      };
    }
    return new Promise((resolve, reject) => {
      const id = crypto.randomUUID();
      waiting.set(id, { resolve, reject, onProgress });
      worker.postMessage({ id, task, payload });
    });
  }

  function diffInWorker(texts, tell) {
    tell("Loading the model. The first comparison downloads about 30 MB.");
    return inWorker("diff", texts, (progress) =>
      tell(progress.total ? `Judging edit ${progress.done + 1} of ${progress.total}.` : "Lining up the clauses."),
    );
  }

  async function findEngine() {
    if (document.body.dataset.engine === "browser") return diffInWorker;
    try {
      const answer = await fetch("api/health");
      if (answer.ok && (await answer.json()).status) return askServer;
    } catch {
      // a plain copy of this page has no server
    }
    return null;
  }

  async function compare() {
    const ask = await findEngine();
    $("#offline").hidden = Boolean(ask);
    $("#private").hidden = document.body.dataset.engine !== "browser";
    $("#live").hidden = !ask;
    if (!ask) return;

    const [old, fresh, run, result] = [$("#old-text"), $("#new-text"), $("#run"), $("#result")];
    $("#sample").addEventListener("click", async () => {
      const sample = await (await fetch("data/sample.json")).json();
      old.value = sample.old;
      fresh.value = sample.new;
      run.click();
    });
    run.addEventListener("click", async () => {
      run.disabled = true;
      const tell = (text) => result.replaceChildren(el("p", { class: "muted" }, text));
      tell("Reading both versions.");
      try {
        const report = await ask({ old: old.value, new: fresh.value, doc_type: $("#doc-type").value }, tell);
        const counts = { total: report.edits_total, material: report.edits_material, possible: report.edits_possible };
        const changes = counts.material === 1 ? "changes" : "change";
        const more = counts.possible ? `, ${number.format(counts.possible)} more might` : "";
        const words = `${plural(counts.total, "edit")}, ${number.format(counts.material)} of them ${changes} what the text means${more}.`;
        const silent = `Both versions say they were last updated on ${day(report.stated_new)}.`;
        result.replaceChildren(
          el("h3", {}, words),
          ...(report.silent ? [el("p", {}, silent)] : []),
          ...report.notes.map((note) => el("p", { class: "muted" }, note)),
          editList(report.edits, { material: report.threshold, possible: report.threshold_possible }, counts),
        );
      } catch (error) {
        result.replaceChildren(el("p", {}, `The comparison did not work. ${error.message}`));
      } finally {
        run.disabled = false;
      }
    });
  }

  window.FinePrint = { $, el, day, plural, editList, inWorker }; // for live.js

  // ---------------------------------------------------------------------------------------------
  // Start
  // ---------------------------------------------------------------------------------------------

  async function start() {
    const load = async (name) => (await fetch(`data/${name}.json`)).json();
    const [findings, documents] = await Promise.all([load("findings"), load("explorer")]);
    lead(findings.lead);
    for (const [id, text] of Object.entries(findings.text)) $(`#${id}`).textContent = text;
    explorer(documents);
    lineChart($("#ai-chart"), {
      dates: findings.ai.dates,
      ticks: findings.ai.ticks,
      series: findings.ai.series.map((line, index) => ({ ...line, color: `var(--s${index + 1})` })),
    });
    quoteLists($("#ai-quotes"), findings.ai.quotes);
    barChart($("#silent-chart"), { ...findings.silent, format: (value) => percent(value) });
    barChart($("#groups-chart"), { ...findings.groups, format: (value) => percent(value) });
    barChart($("#benchmark-chart"), { ...findings.benchmark, format: (value) => value.toFixed(3).replace(/^0/, "") });
    barChart($("#contrast-chart"), { ...findings.contrast, format: (value) => percent(value) });
    compare();
  }
  start().catch((error) => {
    $("#sheet").replaceChildren(el("p", {}, `The data files could not be loaded. ${error.message}`));
  });
}
