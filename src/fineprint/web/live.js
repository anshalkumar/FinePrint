// Look up a company, see what matters in its documents, and ask about them.
// The latest texts come straight from Open Terms Archive when a company is opened. Questions are
// answered inside the page (see site/worker.js). On a copy without the live data nothing is shown.
{
  const { $, el, day, plural, editList, inWorker } = window.FinePrint;
  const POPULAR = ["Spotify", "Instagram", "Netflix", "WhatsApp", "ChatGPT", "TikTok", "Amazon.com", "PayPal"];
  // What people type, and the name that the archive uses.
  const ALIASES = { meta: "Facebook", anthropic: "Claude.ai", claude: "Claude.ai", gpt: "ChatGPT", fb: "Facebook", insta: "Instagram", "prime video": "Amazon Prime", "twitter / x": "X" };
  const LEVELS = { watch: "Watch out", good: "In your favour", note: "Good to know" };
  const YEAR = 365 * 24 * 3600 * 1000;
  const MOST = 1_500_000; // characters that a visitor may paste

  const plain = (text) => text.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, " ").trim();

  async function json(path) {
    const answer = await fetch(path);
    if (!answer.ok) throw new Error(`${path} could not be loaded (status ${answer.status}).`);
    return answer.json();
  }

  /** The id that git gives a text, to see whether it is the one the daily refresh has read. */
  async function blobId(buffer) {
    const head = new TextEncoder().encode(`blob ${buffer.byteLength}\0`);
    const whole = new Uint8Array(head.length + buffer.byteLength);
    whole.set(head);
    whole.set(new Uint8Array(buffer), head.length);
    const hash = await crypto.subtle.digest("SHA-1", whole);
    return Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
  }

  const copyPath = (company, doc) => [company.name, `${doc.type}.md`].map(encodeURIComponent).join("/");

  async function latest(company, doc) {
    const address = `https://raw.githubusercontent.com/${doc.repo}/main/${copyPath(company, doc)}`;
    const answer = await fetch(address, { cache: "no-cache" });
    if (!answer.ok) throw new Error(`status ${answer.status}`);
    const buffer = await answer.arrayBuffer();
    return { type: doc.type, text: new TextDecoder().decode(buffer), fresh: (await blobId(buffer)) !== doc.sha };
  }

  /** Ask the worker, and say in `tell` what it is doing. */
  function consult(company, question, tell) {
    tell("Loading the reader. The first time, this downloads about 50 MB.");
    const documents = company.texts.map(({ type, text }) => [type, text]);
    return inWorker("consult", { key: company.key, documents, question }, (progress) =>
      tell(progress.total ? `Reading clause ${progress.done + 1} of ${progress.total}.` : "Searching the documents."),
    );
  }

  // ---------------------------------------------------------------------------------------------
  // What matters
  // ---------------------------------------------------------------------------------------------

  function quote(row) {
    return el(
      "blockquote",
      { class: "clause" },
      row.lead_in ? el("span", { class: "muted" }, `${row.lead_in} `) : null,
      el("span", { class: "body" }, row.text),
    );
  }

  const source = (row) => el("p", { class: "muted small" }, [row.doc, row.heading].filter(Boolean).join(", "));

  function matterRow(row) {
    return el(
      "article",
      { class: `matter ${row.says ? row.level : "unsure"}` },
      row.says ? el("p", { class: "small muted" }, row.question) : null,
      row.says ? el("h4", {}, row.says, " ", el("span", { class: "badge" }, LEVELS[row.level])) : el("h4", {}, row.question),
      el("details", { open: row.level === "watch" && Boolean(row.says) }, el("summary", { class: "small" }, row.says ? "Read the clause" : "Read the closest clause"), quote(row), source(row)),
      el("p", { class: "small" }, row.why),
    );
  }

  function mattersList(matters) {
    if (!matters.length) return [el("p", {}, "None of the usual topics were found in this text. You can still ask about it.")];
    const warnings = matters.filter((row) => row.says && row.level === "watch").length;
    return [
      el("h3", {}, warnings ? `${plural(warnings, "thing")} to watch out for` : "What the documents say"),
      ...matters.map(matterRow),
    ];
  }

  // ---------------------------------------------------------------------------------------------
  // Chat
  // ---------------------------------------------------------------------------------------------

  function answerNodes(answer) {
    const [first] = answer.quotes;
    const lead = {
      found: first?.says ? `${first.says}.` : `The ${first?.doc} answers this best here:`,
      near: "I found no clear answer. These clauses come closest.",
      nothing: "I found nothing about that in these documents. The company may cover it somewhere else, such as on a help page.",
    }[answer.status];
    return [el("p", {}, el("b", {}, lead)), ...answer.quotes.flatMap((row) => [quote(row), source(row)])];
  }

  /** `open(name, question)` shows another company and asks it the same question. */
  function chat(company, findCompany, open) {
    const log = el("div", { class: "log", role: "log", "aria-live": "polite", tabindex: "0", "aria-label": "Conversation" });
    const input = el("input", { type: "text", id: "question", maxlength: "300", autocomplete: "off", placeholder: "Can they close my account?" });
    const send = el("button", { type: "submit", class: "main" }, "Ask");
    let last = "";

    function say(who, ...nodes) {
      const message = el("div", { class: `message ${who}` }, ...nodes);
      log.append(message);
      log.scrollTop = message.offsetTop - log.offsetTop - 8;
      return message;
    }

    async function ask(question) {
      const other = question.match(/^(?:and|what about|how about|and what about|same for)\s+(?:(?:for|on|at|with)\s+)?(.+?)\s*\??$/i);
      const target = other && last && findCompany(other[1]);
      if (target && target.name !== company.name) return open(target, last);
      last = question;
      say("me", el("p", {}, question));
      const reply = say("it", el("p", { class: "muted" }, "One moment."));
      send.disabled = true;
      try {
        await company.ready;
        if (!company.texts) throw new Error("The documents could not be loaded. Try again in a minute.");
        const { result } = await consult(company, question, (text) => reply.replaceChildren(el("p", { class: "muted" }, text)));
        reply.replaceChildren(...answerNodes(result));
      } catch (error) {
        reply.replaceChildren(el("p", {}, `That did not work. ${error.message}`));
      } finally {
        send.disabled = false;
        log.scrollTop = reply.offsetTop - log.offsetTop - 8;
      }
    }

    const form = el(
      "form",
      {
        onsubmit: (event) => {
          event.preventDefault();
          const question = input.value.trim();
          if (!question || send.disabled) return;
          input.value = "";
          ask(question);
        },
      },
      el("label", { for: "question", class: "small" }, el("b", {}, `Ask about ${company.name}`)),
      el("div", { class: "ask" }, input, send),
    );
    const chips = el("div", { class: "chips" });
    /** Questions that the list has answered already need no model. */
    const suggest = (matters) =>
      chips.replaceChildren(
        ...matters.filter((row) => row.says).slice(0, 4).map((row) =>
          el(
            "button",
            {
              type: "button",
              onclick: () => {
                last = row.question;
                say("me", el("p", {}, row.question));
                say("it", ...answerNodes({ status: "found", quotes: [row] }));
              },
            },
            row.question,
          ),
        ),
      );
    const node = el(
      "aside",
      { class: "chat", id: "chat", "aria-label": "Questions" },
      el("h3", {}, "Ask a question"),
      log,
      chips,
      form,
      el("p", { class: "muted small" }, "Answers are quotes from the documents, picked by a small model inside this page. It can miss a clause or pick a wrong one, so check the original before you rely on it. This is not legal advice."),
    );
    return { node, ask, suggest };
  }

  // ---------------------------------------------------------------------------------------------
  // One company
  // ---------------------------------------------------------------------------------------------

  function docLine(company, doc) {
    const old = doc.changed && Date.now() - Date.parse(doc.changed) > YEAR;
    return el(
      "li",
      {},
      doc.url ? el("a", { href: doc.url, rel: "noopener" }, doc.type) : doc.type,
      el("span", { class: "muted" }, doc.changed ? `, last change recorded on ${day(doc.changed)}. ` : ". "),
      el("a", { class: "muted", rel: "noopener", href: `https://github.com/${doc.repo}/blob/main/${copyPath(company, doc)}` }, "Recorded copy"),
      old ? el("b", { class: "old" }, " Nothing new has been recorded for over a year, so this copy may be out of date. Compare it with the original page.") : null,
    );
  }

  function lookup({ checked, companies }, view) {
    const names = new Map(companies.map((company) => [plain(company.name), company]));
    for (const [alias, name] of Object.entries(ALIASES)) {
      const company = names.get(plain(name));
      if (company && !names.has(plain(alias))) names.set(plain(alias), company);
    }
    const findCompany = (text) => names.get(plain(text));
    let shown = 0;

    /** Draw the page of a company, whether it is tracked or pasted. */
    function draw(company, header) {
      const list = el("div", { class: "matters", "aria-live": "polite" });
      const talk = chat(company, findCompany, show);
      view.replaceChildren(
        el("header", { class: "company" }, el("h3", {}, company.name), ...header, el("a", { class: "small jump", href: "#chat" }, "Ask a question about it")),
        el("div", { class: "columns" }, list, talk.node),
      );
      return {
        ask: talk.ask,
        wait: (text) => list.replaceChildren(el("p", { class: "muted" }, text)),
        fill: (matters) => {
          list.replaceChildren(...mattersList(matters));
          talk.suggest(matters);
        },
      };
    }

    /** Read the documents again in the page. */
    async function reread(company, page) {
      const { result } = await consult(company, null, page.wait);
      page.fill(result);
    }

    async function show(entry, question = null) {
      const turn = ++shown;
      const company = { ...entry, key: `${entry.slug}-${turn}`, texts: null };
      const status = el("p", { class: "small", role: "status" }, "Checking for a newer version.");
      const missing = entry.missing.map((type) =>
        el("li", { class: "muted" }, `${type}: the archive has no readable English copy, so it is not included here.`),
      );
      const page = draw(company, [status, el("ul", { class: "small" }, entry.docs.map((doc) => docLine(entry, doc)), missing)]);
      history.replaceState(null, "", `#company/${entry.slug}`);
      const daily = json(`live/companies/${entry.slug}.json`).then(({ matters }) => matters);
      company.ready = Promise.all(entry.docs.map((doc) => latest(entry, doc))).then(
        (texts) => (company.texts = texts),
        () => null,
      );
      if (question) page.ask(question);
      const since = day(checked.slice(0, 10));
      try {
        page.wait("Loading.");
        page.fill(await daily);
      } catch (error) {
        page.wait(`The list could not be loaded. ${error.message}`);
      }
      const texts = await company.ready;
      if (turn !== shown) return;
      if (!texts) {
        status.textContent = `The latest version could not be reached just now. This list is from ${since}.`;
      } else if (!texts.some((text) => text.fresh)) {
        status.textContent = "Checked just now. This is the latest recorded version.";
      } else {
        status.textContent = `The text has changed since the refresh on ${since}. Reading the new version now.`;
        try {
          await reread(company, page);
          status.textContent = "Checked just now. The text was new, so it was read again for you.";
        } catch (error) {
          status.textContent = `The text has changed since ${since}, but reading it again did not work. ${error.message}`;
          daily.then(page.fill, () => null);
        }
      }
    }

    function offerPaste(name) {
      shown++;
      const text = el("textarea", { id: "pasted", spellcheck: "false", maxlength: String(MOST) });
      const note = el("p", { class: "small", role: "status" });
      const read = async () => {
        if (text.value.trim().length < 200) {
          note.textContent = "Paste the whole document first.";
          return;
        }
        const turn = ++shown;
        const company = { name, key: `pasted-${turn}`, texts: [{ type: "Pasted text", text: text.value }], ready: null };
        const page = draw(company, [el("p", { class: "small" }, "Read from the text you pasted. It stays in this page.")]);
        try {
          await reread(company, page);
        } catch (error) {
          page.wait(`That did not work. ${error.message}`);
        }
      };
      const search = `https://www.google.com/search?q=${encodeURIComponent(`${name} terms of service`)}`;
      view.replaceChildren(
        el(
          "div",
          { class: "paste" },
          el("h3", {}, `${name} is not tracked yet`),
          el("p", {}, "You can still read it here. ", el("a", { href: search, rel: "noopener", target: "_blank" }, "Find its terms"), ", copy the whole page and paste it below."),
          el("label", { for: "pasted", class: "small" }, el("b", {}, "Terms or privacy policy, in English")),
          text,
          el("div", { class: "actions" }, el("button", { type: "button", class: "main", onclick: read }, "Show what matters")),
          note,
        ),
      );
    }

    search(companies, names, show, offerPaste);
    $("#tracked").textContent = `${companies.length} companies are tracked. The list was refreshed on ${day(checked.slice(0, 10))}, and a company is checked again when you open it.`;
    const wanted = location.hash.match(/^#company\/([a-z0-9-]+)$/);
    const entry = wanted && companies.find((company) => company.slug === wanted[1]);
    if (entry) show(entry).then(() => null);
    if (entry) $("#company").scrollIntoView();
  }

  // ---------------------------------------------------------------------------------------------
  // Search box with suggestions
  // ---------------------------------------------------------------------------------------------

  function search(companies, names, show, offerPaste) {
    const [input, options] = [$("#company-name"), $("#company-options")];
    let active = -1;
    let found = [];

    function close() {
      options.hidden = true;
      input.setAttribute("aria-expanded", "false");
      input.removeAttribute("aria-activedescendant");
      active = -1;
    }
    function choose(company) {
      input.value = company.name;
      close();
      show(company);
    }
    function matches(query) {
      const exact = names.get(query);
      const rest = companies.filter((company) => company !== exact && ` ${plain(company.name)}`.includes(` ${query}`));
      const inside = companies.filter((company) => company !== exact && !rest.includes(company) && plain(company.name).includes(query));
      return [exact, ...rest, ...inside].filter(Boolean).slice(0, 8);
    }
    function mark(index) {
      active = index;
      [...options.children].forEach((option, place) => option.setAttribute("aria-selected", String(place === index)));
      if (index < 0) input.removeAttribute("aria-activedescendant");
      else input.setAttribute("aria-activedescendant", options.children[index].id);
    }
    function fill() {
      const query = plain(input.value);
      found = query ? matches(query) : [];
      options.replaceChildren(
        ...found.map((company, index) =>
          el(
            "div",
            // pointerdown comes before the box loses the focus
            { role: "option", id: `option-${index}`, "aria-selected": "false", onpointerdown: (event) => (event.preventDefault(), choose(company)) },
            company.name,
          ),
        ),
      );
      if (!found.length) return close();
      options.hidden = false;
      input.setAttribute("aria-expanded", "true");
      mark(-1);
    }
    input.addEventListener("input", fill);
    input.addEventListener("blur", close);
    input.addEventListener("keydown", (event) => {
      if (event.key === "Escape") close();
      if (options.hidden || !["ArrowDown", "ArrowUp"].includes(event.key)) return;
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      mark((active + step + found.length) % found.length);
    });
    $("#lookup").addEventListener("submit", (event) => {
      event.preventDefault();
      const query = plain(input.value);
      if (!query) return;
      const company = found[active] ?? names.get(query) ?? matches(query)[0];
      if (company) return choose(company);
      close();
      offerPaste(input.value.trim().slice(0, 60));
    });
    $("#popular").append(
      ...POPULAR.map((name) => names.get(plain(name)))
        .filter(Boolean)
        .map((company) => el("button", { type: "button", onclick: () => choose(company) }, company.name)),
    );
  }

  // ---------------------------------------------------------------------------------------------
  // New changes
  // ---------------------------------------------------------------------------------------------

  function recent({ limits, changes }, step = 10) {
    const list = $("#recent-list");
    $("#recent-note").textContent = changes.length
      ? `${plural(changes.length, "document")} changed in a way that affects your rights, your duties or your data. Open one to see the edits.`
      : "No tracked document changed its meaning.";
    const row = (change) => {
      const holder = el("div", { class: "update" });
      const toggle = () => {
        const old = $(".edits", holder);
        button.setAttribute("aria-expanded", String(!old));
        if (old) old.remove();
        // Only the edits that matter are stored for this list.
        else holder.append(editList(change.edits, limits, { total: change.material, material: change.material, possible: 0 }));
      };
      const button = el(
        "button",
        { type: "button", "aria-expanded": "false", onclick: toggle, class: "wide" },
        el("b", {}, change.service),
        el("span", { class: "small" }, change.type, change.silent ? el("span", { class: "badge silent" }, "Date not changed") : null),
        el("span", { class: "small count" }, `${day(change.date)}, ${plural(change.material, "edit")} that matter${change.material === 1 ? "s" : ""}`),
      );
      holder.append(button);
      return holder;
    };
    const more = el("button", { type: "button", class: "plain" }, "Show more");
    let place = 0;
    const grow = () => {
      more.before(...changes.slice(place, place + step).map(row));
      place += step;
      more.hidden = place >= changes.length;
    };
    more.addEventListener("click", grow);
    list.append(more);
    grow();
  }

  async function start() {
    if (document.body.dataset.engine !== "browser") return;
    const index = await json("live/index.json");
    for (const node of document.querySelectorAll("[data-live]")) node.hidden = false;
    lookup(index, $("#company-view"));
    recent(await json("live/changes.json"));
  }
  start().catch((error) => console.warn(`No live data: ${error.message}`));
}
