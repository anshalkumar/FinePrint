# Model card: fineprint-tiny

## What it does

It reads two texts and says how likely it is that the second one tells the reader something that the
first one does not. FinePrint uses that one answer in two ways:

* **Judging an edit.** The texts are a clause before and after an edit. A high score means that the edit
  changes a right, a duty, a limit or a data practice.
* **Reading a clause about AI training.** The second text is one of four statements, such as "People can
  opt in to or opt out of AI training." A low score means that the clause says so.

Three linear models over words come with it, in one more file (0.9 MB). Two of them name what a
clause is about (8 types from terms of service, 12 from privacy policies). The third one answers the
questions about AI training too. How the two answers are mixed was chosen on the development companies:
half and half for "permits" and "choice", only the network for "denies", and only the words for
"restricts", because the network confuses "you may not train on our content" with "we do not train on
yours".

## What it is

A BERT with 6 layers, 256 hidden units and 12.8 million parameters. It started as
[xtremedistil-l6-h256-zeroshot-v1.1-all-33](https://huggingface.co/MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33),
a small entailment model. It was trained as described in the [README](../README.md#how-it-works),
exported to ONNX and stored as 8-bit integers.

| | Before | Shipped file |
| --- | --- | --- |
| Size | 51.0 MB | 13.9 MB |
| One edit on one CPU core | 19.2 ms | 4.5 ms |
| Average precision on the dev companies | 0.884 | 0.884 |

## Use it for

Sorting the edits between two versions of an English terms of service, privacy policy or similar page,
so that a person reads the ones that matter first.

## Do not use it for

* legal advice, or automatic decisions about people or companies;
* claims about why a company made a change;
* contracts that do not address consumers (leases, employment, supply), which it has never seen;
* texts in other languages.

## Scores

See the [README](../README.md#results). They were measured on 91 companies that no part of the training
had seen.

## Training data

| Data | Used for | Terms |
| --- | --- | --- |
| [Open Terms Archive](https://opentermsarchive.org) | labelled and unlabelled edits, AI clauses | ODC-BY 1.0 |
| Planted and reworded clauses, made from it | practice | ODC-BY 1.0 |
| [VitaminC](https://github.com/TalSchuster/VitaminC) | practice | CC BY-SA 3.0 |
| [IteraTeR](https://huggingface.co/datasets/wanyu/IteraTeR_human_sent) | practice | Apache 2.0 |
| [PAWS](https://github.com/google-research-datasets/paws) | practice | free for any use, with credit |
| [UNFAIR-ToS, from LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue) | clause types | CC BY 4.0 |
| [OPP-115, from PrivacyGLUE](https://github.com/infsys-lab/privacy-glue) | clause types | research, teaching and scholarship only |

## Licence of the weights

The base model is under the MIT licence. One of the teachers
([legal-bert-small-uncased](https://huggingface.co/nlpaueb/legal-bert-small-uncased)) and part of the
practice data are under share-alike licences, so these weights are shared under CC BY-SA 4.0.

OPP-115 is released for research, teaching and scholarship only. It was used for one of the linear
models, the one that names clause types in privacy policies, and not for the model that judges edits. If
you want to use FinePrint in a commercial product, ask for a licence for OPP-115 or leave that model
out: `python scripts/08_train.py tags --skip-opp115`.
