# FinePrint

**A diff for legal text that reads for meaning.** Give it two versions of a terms of service or a
privacy policy. It lines up the clauses, throws away the noise, and puts the edits that change a
right, a duty, a limit or a data practice at the top.

**[Try it in your browser](https://anshalkumar.github.io/FinePrint/)**. There is nothing to install, and the texts you compare stay on
your device.

**New: look up a company.** The site follows the current terms of more than 450 companies. Search for
one to see the clauses that matter, then ask questions about the rest. Every answer is a quote.

![An update of a real document in the FinePrint demo](docs/images/demo.png)

Companies edit these pages all the time. Many edits are typos, new links or rewordings. Others move
disputes to arbitration or open your data to a new use. An ordinary diff shows all of them the same
way, and embeddings do not help much: "we **do not** sell your data" and "we sell your data" are
neighbours in embedding space.

FinePrint was built on 63,039 real versions of 1,744 documents by 399
companies, collected by [Open Terms Archive](https://opentermsarchive.org). The oldest are from 2012.

## Results

Tested on 295 edits by 91 companies that no part of the training had seen. 45% of them change the
meaning, according to labels that a large language model wrote under
[written guidelines](docs/annotation_guidelines.md) (see [Limits](#limits)).

| Method | Average precision (95% range) | Trick test |
| --- | --- | --- |
| **FinePrint** | **0.89** (0.84 to 0.93) | **95%** |
| TF-IDF + logistic regression, trained on the same labels | 0.81 (0.73 to 0.88) | 22% |
| Entailment model as it comes (DeBERTa-v3 small) | 0.58 (0.50 to 0.66) | 100% |
| Edit distance | 0.58 (0.50 to 0.65) | 0% |
| Embedding distance (bge-small) | 0.57 (0.50 to 0.65) | 68% |
| Legal keywords | 0.46 (0.40 to 0.54) | 41% |

**Average precision** is 1.0 when every edit that matters is ranked above every edit that does not. A
random order gets 0.45 here. **The trick test** has 60 sentences. Each one comes with a harmless
rewording and with a small real change, such as "must" turning into "may", and the real change has to
score higher. Guessing gets 50%.

* **FinePrint is the only method that does well on both.** An entailment model catches every real change
  in the trick test, but on real edits a new postal address alarms it as much as a new arbitration
  clause. TF-IDF learns which topics matter, but it does not see what one small word does.
* The lead over TF-IDF is 0.08 (95% range 0.02 to 0.14). It comes mostly from added and removed clauses.
  On the 119 rewritten clauses alone the two are close (0.72 and 0.70), and both ranges are wide.

A report sorts the edits into three groups. On the same test edits:

| Group | Share of all edits | How many of them matter |
| --- | --- | --- |
| Changes the meaning | 40% | 85% |
| Might change the meaning | 16% | 38% |
| Keeps the meaning | 44% | 12% |

Someone who reads only the first group sees 75% of the edits that matter. The first two groups together
hold 89%.

### What each training step adds

| Model | Average precision | On rewritten clauses | Trick test |
| --- | --- | --- | --- |
| Tiny model, labelled edits only | 0.86 | 0.71 | 74% |
| Tiny model, practice first | 0.87 | 0.64 | 84% |
| **Tiny model, practice and teachers (this is the one that ships)** | **0.89** | **0.72** | **95%** |
| *Teachers* | | | |
| Legal BERT | 0.84 | 0.60 | 53% |
| Larger entailment model (DeBERTa-v3 xsmall) | 0.89 | 0.65 | 95% |
| TF-IDF + logistic regression | 0.81 | 0.70 | 22% |
| Average of all teachers | 0.91 | 0.77 | 73% |

Rows with several training runs show their mean.

### Clauses about AI training

FinePrint also reads what a clause says about training AI. Measured on 236 clauses by 51 companies that
it had never seen:

| The clause says that | F1 | F1 of hand-written patterns |
| --- | --- | --- |
| the company may train AI on people's data | 0.84 | 0.71 |
| the company does not do this, or not for some data | 0.86 | 0.73 |
| people have a choice | 0.85 | 0.67 |
| others may not train AI on the service | 0.77 | 0.58 |
| **Mean** (95% range) | **0.83** (0.76 to 0.90) | 0.67 (0.57 to 0.75) |

One of these labels broke the written rules and was corrected after the final test. That moved the mean
from 0.832 to 0.830.

### Public benchmarks for clause types

| Test set | Score | FinePrint (0.9 MB, linear) | BERT | A BERT for the domain |
| --- | --- | --- | --- | --- |
| UNFAIR-ToS, [LexGLUE](https://arxiv.org/abs/2110.00976) | macro / micro F1 | 0.81 / 0.96 | 0.81 / 0.96 | 0.83 / 0.96 (Legal-BERT) |
| OPP-115, [PrivacyGLUE](https://github.com/infsys-lab/privacy-glue) | macro / micro F1 | 0.73 / 0.78 | 0.78 / 0.84 | 0.82 / 0.87 (PrivBERT) |

The scores of the other models are the published ones.

### Where it still fails

Reading all 50 mistakes on the test set shows three patterns:

* **A new company behind the contract.** "Glassdoor LLC" becomes "Indeed, Inc", and the model takes it
  for a new name. 4 of the 33 missed edits are of this kind.
* **Rows of a table.** One cookie or one price that disappears from a table is a fragment with few words
  to go by.
* **Sentences that sound legal but state nothing.** Definitions, help texts and a table of contents make
  up most of the 17 false alarms.

All numbers are in [`results/metrics.json`](results/metrics.json). The model and all its settings were
fixed before the test set was scored.

## Try it

```bash
pip install ".[api]"
fineprint diff examples/old.md examples/new.md --type "Terms of Service"
fineprint serve        # web demo and API on http://127.0.0.1:8080
```

The second command prints the edits that matter, the borderline ones, and a warning when the page still
shows its old date:

```text
15 edits, 5 of them change what the text means, 2 more might (16 clauses before, 17 after).
Silent edit: the page still says it was updated 2025-02-14.

1. 1.00  Disagreements
   added · Arbitration
   {+You agree that any claim will be decided by binding arbitration and not by a court.+}

2. 0.99  Your photos
   modified · Rules out AI training · Offers a choice about AI training
   We do not use your photos or messages to train artificial intelligence models{+, unless this is switched on in your settings+}.

3. 0.98  Payments
   modified
   You can cancel your subscription at any time [-and we will refund the-] {+, but we do not refund+} unused months.
...
```

The model ships with the package (14 MB, about 5 ms per edit on one CPU core). It needs no
GPU, no PyTorch and no API key, and the texts never leave your computer. From Python:

```python
from fineprint import compare

report = compare(old_text, new_text, doc_type="Privacy Policy")
for edit in report.material:  # report.possible holds the borderline edits
    print(f"{edit.material:.2f}", edit.topics, edit.new or edit.old)
print("Same date on both versions:", report.silent)
```

`POST /api/diff` takes `{"old": "...", "new": "...", "doc_type": "..."}` and returns the same report
as JSON.

The [public site](https://anshalkumar.github.io/FinePrint/) has no server at all. `python scripts/build_site.py`
(after `python scripts/update_live.py --out dist/live`, with `--live dist/live`) packs the demo into static files, and the comparison runs in the page: the Python package in
[Pyodide](https://pyodide.org) and the network in [ONNX Runtime Web](https://onnxruntime.ai). On 294 edits it
put all but 2 on the same side of the "changes the meaning" line as the native package. The `Dockerfile` runs the demo on port 7860, which is what Hugging Face Spaces expects.

## Look up a company

The public site answers three questions about a company's current documents.

* **What matters in them?** [`matters.py`](src/fineprint/matters.py) knows 13 topics that affect most
  people, such as selling data, AI training, class actions, refunds and closed accounts. Narrow,
  readable patterns say in plain words what a clause does. FinePrint's own network does this for AI
  training. A clause that fits no pattern is quoted without a verdict.
* **What about my question?** [`answers.py`](src/fineprint/answers.py) is the chat. A word search picks
  up to 30 clauses, and a small cross-encoder
  ([ms-marco-MiniLM-L6](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)) reads each one
  together with the question. The answer is one to three quotes, or "I found nothing about that".
  Nothing is generated, so nothing can be invented. It runs inside the page, without an API key.
* **Is this still the current text?** Open Terms Archive records the pages several times a day. A daily
  [workflow](.github/workflows/site.yml) reads all documents again with
  [`update_live.py`](scripts/update_live.py) and lists what changed in the last 30 days. When a visitor
  opens a company, the page also fetches its latest version. If that is newer, the page reads it again
  on the spot.

A company that is not tracked can be read too: paste its terms into the page.

How good is it? A language model read both checks below, so they have the same limit as the other labels.

| Check | Result |
| --- | --- |
| 49 questions that were not used to build the chat | 42 got an answer, and 33 of those (79%) held a clause that answers the question |
| 70 random verdicts from the list of what matters | 65 right (93%) |

The questions are in [`questions.csv`](data/annotations/questions.csv). The patterns behind three of the
five wrong verdicts were corrected after the check.

```python
from fineprint.ranker import ask, matters  # downloads the 23 MB cross-encoder once

documents = [("Terms of Service", terms_text), ("Privacy Policy", privacy_text)]
for finding in matters(documents):
    print(finding.level, finding.matter.question, finding.passage.clause.text)
print(ask(documents, "Can I get my money back?").quotes[0].passage.clause.text)
```

## What it found

All numbers in this section come from [`scripts/12_analyse.py`](scripts/12_analyse.py) and are stored in
[`results/findings.json`](results/findings.json).

### AI training clauses went from rare to common

![Share of 105 companies with clauses about AI training, by month](docs/images/ai_training.png)

In January 2022, 3% of 105 companies said that they may train AI on people's data. In December 2026 it
is 24%. Clauses that forbid others to train AI on the service went from 1% to 18%, and some companies
have both.

The 105 companies are the ones whose pages have been recorded since January 2022 and still changed
after June 2026. All their clauses about AI were labelled one by one, so the chart does not depend on
the model. With the 82 companies whose pages stopped changing before that, the 24% becomes 15%.

### One in five updates that change the meaning keeps the old date

Many pages show a date, such as "Last updated: 4 January 2021". FinePrint found 2,815 updates that
changed the meaning of such a page. In 19% of them (95% range 14% to 23%) the date was more than a month
old when the text changed, and it was still the same a month later. Small updates do this most often:

| Size of the update | Updates | Kept the old date |
| --- | --- | --- |
| One edit | 312 | 38% |
| 2 to 10 edits | 1,168 | 22% |
| More than 10 edits | 1,335 | 11% |

Three examples:

* **GitHub, terms, 29 September 2025.** A new section sets rules for anyone who collects public content
  from GitHub to train a commercial AI system. The page kept "Effective date: November 16, 2020" until
  April 2026.
* **WhatsApp, terms, 12 March 2026.** New rules cover accounts that parents manage for children under 13.
  The page still says "Effective Date: January 4, 2021".
* **Tumblr, terms, 27 September 2021.** The minimum age of 16 now also applies in the United Kingdom. The
  date stayed at 21 July 2021 until the next update, in January 2022.

This says nothing about intent. A company may have announced the change in another way, for example by
email. As a check, a language model read 50 of these updates one by one: 40 were right, 4 doubtful and
6 wrong, half of those because the date belonged to something else on the page. If that holds for all of
them, the true share is closer to 15%. The list is in
[`data/annotations/silent_check.csv`](data/annotations/silent_check.csv).

### Many updates change nothing that matters

40% of the 11,780 lasting updates have no edit that clearly changes the meaning. Of the 80,848 clauses
that were rewritten in place, 26% got a new meaning.

## How it works

```mermaid
flowchart LR
  A[63,039 recorded versions] --> B[Split into clauses]
  B --> C[Remove capture noise]
  C --> D[Pair old and new clauses]
  D --> E[Tiny model judges each edit]
  E --> F[Ranked report]
```

**Split** ([`segment.py`](src/fineprint/segment.py)). A page becomes sentences and list items. Each one
keeps its heading and the sentence above its list, because "Biometric data" means nothing without
"We collect:". Menus, tables of links and text in other languages are left out.

**Remove noise** ([`timeline.py`](src/fineprint/timeline.py)). Recorded pages flicker: a block fails to
load, or the page comes back in German for a day. Comparing neighbouring versions turns each flicker
into two false edits. So every clause gets a timeline of when it was present. A clause that vanishes
and returns within 45 days never left, and one that shows up for less than 14 days was never there.
This turns 58,698 recorded changes into 11,780 lasting updates.

**Pair** ([`align.py`](src/fineprint/align.py)). Hungarian matching pairs each removed clause with its
most likely successor, then sentences that were split or merged are folded together. Clauses that only
moved do not count as edits.

**Judge** ([`encoding.py`](src/fineprint/encoding.py)). The model reads the old and the new clause as a
pair. The words that differ are marked and long unchanged stretches are cut, so it does not have to
search two paragraphs for the difference. It also sees the document type, the heading and the lead-in.

### How a 14 MB model learned this from 813 labelled edits

The job needs two skills, and no model here had both. An entailment model notices that a sentence no
longer says the same, but not whether the difference matters to anyone. A legal BERT learns which edits
matter in a contract, but it walks past "approximate" turning into "precise".

1. **Practice.** The tiny model starts out as an
   [entailment model](https://huggingface.co/MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33)
   with 13 million parameters. It practises on 41,000 edits whose labels were free or nearly
   free: real clauses with a planted change (a dropped "not", a longer deadline, a new recipient),
   one-word swaps with a synonym or with a different word, clauses translated into German or French and
   back, and three public data sets of edits and paraphrases.
2. **Teachers.** Four kinds of model learn the labelled edits: the tiny model itself, a legal BERT, a
   larger entailment model, and TF-IDF with logistic regression. They make different mistakes, so
   their average is more reliable than any one of them.
3. **Student.** The teachers score 20,000 unlabelled edits, and the tiny model learns to reproduce their
   average while it keeps practising. Stored as 8-bit integers, it is the file that ships.

The same model also reads clauses about AI training. An entailment model answers "does the second text
follow from the first?", so the second text can just as well be a statement: "People can opt in to or
opt out of AI training." It learned four such statements from 376 labelled clauses in the same training
run. A linear model over words answers the same four questions. The two are averaged, or only one of
them is used, whichever worked best for that statement on the development companies.

What a clause is about (arbitration, data retention and so on) is mostly a matter of vocabulary, so two
more linear models do that.

## What did not work

* **Comparing neighbouring versions.** Four in five recorded changes turned out to be capture noise.
  That is why the timeline step exists.
* **A legal BERT as the product.** Practice brought it to 53 to 62% on the first trick test. Then 813
  labels washed that out again, down to 38 to 53%, where 50% is guessing. It is good on real edits, so
  it stayed on as a teacher.
* **One-sided practice.** One-word swaps were first added with a single label, "changed". The model
  learned that any small edit is a change, and its average precision on real changed clauses fell from
  0.70 to 0.57. Adding as many swaps with a true synonym fixed it.
* **One network for everything.** A version with 27 outputs judged edits well but never learned the
  clause types or the AI statements. Asking the AI question in the form the model already knew, and
  leaving the clause types to a linear model, solved both.
* **Better or worse for the user?** The labels say whether a change helps or hurts, but no model could
  predict it for companies it had not seen (AUC between 0.54 and 0.60). FinePrint does not show it.
* **Plain 8-bit export.** It moved the scores by 0.10 on average, because a few units in one layer take
  huge values. Keeping that single layer in full precision brings the shift down to 0.007.

## Limits

* **The labels were written by a language model**, not by lawyers. It followed written
  [guidelines](docs/annotation_guidelines.md) and agreed with itself on 98% of 120 items in a second
  pass, but a second pass by the same model cannot find its own blind spots. Read the scores as
  agreement with one careful reader. `python scripts/audit_labels.py` lets you check any part of them.
* The test set is small: 295 edits by 91 companies. That is why every score has a range.
* English only. Text in other languages is skipped, and the report says so if nothing else is left.
* Each edit is judged alone. A definition that changes the meaning of ten other clauses is one edit.
* The company lookup is as current as the archive. Some pages stopped being recorded: about 40% of the
  documents show no change for a year, and the site warns about each of them. It reads the terms of
  service and the privacy policy only, in the version for the country that the archive records.
* This is a reading aid. It is not legal advice.

## Train it yourself

The labelled edits, the AI clauses and the trick tests are in [`data/`](data/README.md).
[`docs/rebuild.md`](docs/rebuild.md) has the commands for every step, from the raw archive to the
numbers on this page. Everything ran on a laptop-class CPU with 4 cores. Practice, teachers and
student take about 70 minutes together.

```bash
pip install -e ".[api,research,dev]"
pytest
python scripts/audit_labels.py --count 50    # check the labels yourself
```

The labelling rules are in [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md), and the
[model card](docs/model_card.md) says what the model is for.

## Data and licences

* **Document versions:** Open Terms Archive contributors,
  [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/). The labels in `data/` quote short parts
  of them and are shared under the same licence.
* **Model weights:** CC BY-SA 4.0, because one of the teachers and part of the practice data are under
  share-alike licences. The part that names clause types in privacy policies was trained on OPP-115,
  which is for research, teaching and scholarship only. The [model card](docs/model_card.md) lists all
  sources and tells you how to train without that one.
* **The cross-encoder for questions** is used as it comes, under Apache 2.0. It was trained on
  [MS MARCO](https://microsoft.github.io/msmarco/), which is meant for non-commercial research.
* **Code:** [MIT](LICENSE).

## Related work

* [Open Terms Archive](https://opentermsarchive.org) records the documents and publishes every
  version. Working out what a change means is left to the reader.
* [ToS;DR](https://tosdr.org) grades the current terms of a service with the help of volunteers.
* Amos et al., [Privacy Policies over Time](https://arxiv.org/abs/2008.09159), trace a million
  policies from the Wayback Machine over two decades.
* Tao et al.,
  [A Longitudinal Measurement of Privacy Policy Evolution for Large Language Models](https://arxiv.org/abs/2511.21758),
  annotate over 3,000 sentence edits by 11 AI providers.
* Guo, [ConsentDiff at Scale](https://arxiv.org/abs/2512.04316), follows policy clauses and consent
  banners through monthly snapshots.

What FinePrint adds is a judgement on each single edit, a model that is small enough to ship with the
code, and a test set to measure such a judgement with.
