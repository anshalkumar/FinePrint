# Data in this repository

Everything here is small enough for git. The large tables are rebuilt by the scripts, see
[docs/rebuild.md](../docs/rebuild.md).

## `annotations/edits.jsonl`

1,256 clause edits from real documents, one JSON object per line.

| Field | Meaning |
| --- | --- |
| `edit_id` | stable id of the edit |
| `split` | `train` (150 companies), `dev` (43) or `test` (91). No company is in two splits |
| `round` | 1 for the first sample, 2 for the extra training edits |
| `company`, `service`, `doc_type`, `collection` | where the edit comes from |
| `commit_old`, `commit_new`, `time_new` | the two versions in the Open Terms Archive repository |
| `kind` | `modified`, `added` or `removed` |
| `heading`, `lead_in` | the section heading, and the sentence above the list the clause is in |
| `old`, `new` | the clause before and after. Empty for added and removed clauses |
| `material` | 1 when the edit changes a right, a duty, a limit or a data practice |
| `direction` | for material edits: `worse`, `better` or `neutral` for the user |

The [guidelines](../docs/annotation_guidelines.md) say how the labels were made, and by whom.

## `annotations/ai_clauses.jsonl`

850 clauses about AI and training, with four yes/no labels: `permits`, `denies`, `choice` and
`restricts`. `round` is 1 for the first sample, and 2 for the clauses added later. The other fields are
the same as above.

## `annotations/second_pass.csv` and `annotations/second_pass_ai.csv`

A second reading of 120 test edits and of 90 AI clauses, made without seeing the first labels.

## `annotations/silent_check.csv`

50 updates that changed the meaning of a page and kept its old date, drawn at random and read one by
one: `right`, `doubtful` or `wrong`, with a reason for the last two.

## `annotations/questions.csv`

49 questions to the chat about current documents (1 January 2027), written before the answers were seen.
`status` is what the chat decided: `found`, `near` or `nothing`. `answered` says, for `found`, whether one
of the quotes answers the question. A language model wrote the questions and read the answers.

## `contrast/dev_pairs.jsonl` and `contrast/test_pairs.jsonl`

Two sets of 60 hand-written sentences, five for each of 12 kinds of change. Each sentence comes with a
rewording that keeps the meaning (`same_meaning`) and a small edit that changes it (`new_meaning`).
They are invented, not taken from a company.

The first set was used while building the model: early versions failed on it, which led to the reworded
and substituted practice edits. The second set was written after that and scored once, at the end.

## `explorer_services.txt`

The services shown in the web demo.

## Licence

The clauses come from [Open Terms Archive](https://opentermsarchive.org) contributors, under the
[Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The labels
and the contrast set are shared under the same licence. The quoted texts belong to the companies that
published them.
