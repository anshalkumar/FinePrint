# Annotation guidelines

Every item is one clause-level edit from a real document: a modified clause (old and new wording), an
added clause, or a removed clause. The annotator sees the document type, the section heading, the
sentence that introduces the list (if any) and the word-level diff. The annotator does not see the
company, the date or any model output.

## Question 1: is the edit material?

**Material (1)** means that a careful user or their lawyer would want to know. The edit changes, adds
or removes at least one of these:

| Area | Examples |
| --- | --- |
| Data practices | what is collected, why, who receives it, how long it is kept, where it goes |
| User duties and limits | what users must or must not do, who may use the service, age limits |
| Company powers and promises | suspension, content removal, unilateral changes, security commitments |
| Money | fees, renewal, refunds, taxes |
| Disputes | arbitration, liability caps, warranties, indemnity, governing law, courts |
| Amounts and time limits | notice periods, retention periods, thresholds |
| Scope | which products, regions, people or legal entities the text covers |
| User choices | new or removed opt-outs, consent, access, deletion or appeal routes |

**Not material (0)** covers everything else:

* typos, grammar, style, word order, and synonyms with the same effect;
* renamed products, companies or defined terms, when the thing itself did not change;
* contact details, links, dates, version labels, section numbers and cross-references;
* headings, menus, introductions, marketing lines and help text;
* added or removed sentences that state no right, duty, limit or data practice.

For an added or removed clause, judge the clause by itself: does it state a right, a duty, a limit
or a data practice? It may have been moved from elsewhere in different words. Alignment is evaluated
separately.

**Unclear (?)** is for extraction debris that cannot be judged. These items are left out.

## Question 2: who does a material edit favour?

* **`-` less favourable to the user**: more collection or sharing, wider company discretion, new
  duties or limits, shorter deadlines, a removed right or promise.
* **`+` more favourable to the user**: new rights or controls, narrower collection, new commitments,
  a removed restriction.
* **`=` neutral, mixed, or it depends on the user.**

## AI training clauses

A separate file, `data/annotations/ai_clauses.jsonl`, holds 850 clauses that mention training,
developing or improving AI or machine learning models. Each one gets four yes/no labels, and more
than one can be yes:

* **permits**: the company may use people's content or data to train or improve AI models;
* **denies**: the company says it does not do this, or not for some data or some customers;
* **choice**: people can opt in or opt out of it;
* **restricts**: the company forbids others to train models on its service or content.

A clause that mentions AI but does none of these gets four times no. That includes clauses that only
say a feature uses AI, that AI answers can be wrong, or that customers can train models for themselves.
Some cases that came up often:

* "We will not use your content to train AI unless you agree" is both **denies** and **choice**.
* "You can opt out of training" is only **choice**, because the clause itself does not say who trains on
  what.
* Improving "the service" is not enough for **permits**. Improving AI features, models or algorithms is.
* A ban on using AI output to build a competing product counts as **restricts**.

## Who labelled the data

The labels were written by a large language model (Claude) that read each item under these
guidelines. No lawyer took part.

The 1,256 edits were labelled in two rounds. The first round (836 edits) covers the train, dev and
test companies. The second (420 edits) was drawn from training companies only, so the test set did
not change when it was added.

The AI clauses were also labelled in two rounds. The first (378 clauses) is a sample from all
companies. The second (472 clauses) added more training examples, and every clause that was still
missing for the companies that have been recorded since January 2022. So the timeline in the README
rests on labels alone and not on a classifier.

As a check on consistency, the same model labelled 120 shuffled test edits a second time without
seeing its first labels. The two passes agree on 98.3% of them (Cohen's kappa 0.97), and on 95.5% of
the modified clauses. For 90 AI clauses of the first round, a second pass gave the same four answers
96.7% of the time (kappa between 0.93 and 1.00 per label). That shows the labels are stable. It does
not show that a person would agree with them, because one model can make the same mistake twice.

`scripts/audit_labels.py` shows a person any part of the set, records their answer before revealing
the stored label, and reports how often the two agree. Until that has been done on a decent sample,
read the scores in this repository as agreement with one careful, machine-made reading.
