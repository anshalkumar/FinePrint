# Rebuild everything

The package ships with a trained model, so none of this is needed to use it. All steps ran on a
machine with 4 CPU cores and 15 GB of memory. The slow ones are the archive (step 1), the reworded
clauses (step 5) and the training (step 8).

```bash
pip install -e ".[api,research,dev]"
```

## 1. The archive

Clone the version repositories of [Open Terms Archive](https://github.com/OpenTermsArchive) as bare
repositories, named `<collection>-versions.git`, into one folder. The collections used here are
`contrib`, `dating`, `genai`, `genai-eu`, `kenya`, `pga`, `user-rights` and `vlopses-us`.

```bash
python scripts/01_build_edits.py --archive ARCHIVE --out data
```

This writes `data/edits.parquet` (one row per clause edit) and `data/documents.parquet`.

## 2 to 4. Labels and baselines

The labelled edits are in `data/annotations/edits.jsonl`. `02_sample_for_annotation.py` and
`02b_sample_more.py` drew them, `03_compile_labels.py` joined them with the labels. To check them
yourself, run `python scripts/audit_labels.py`.

```bash
python scripts/04_baselines.py --out data/baseline_scores.parquet
```

## 5 and 6. The practice set

Download these into their own folders first:

* [VitaminC](https://github.com/TalSchuster/VitaminC), the "revision flagging" files
* [IteraTeR](https://huggingface.co/datasets/wanyu/IteraTeR_human_sent)
* [PAWS](https://huggingface.co/datasets/google-research-datasets/paws), `labeled_final`
* the four translation models `Helsinki-NLP/opus-mt-{en-de,de-en,en-fr,fr-en}`

```bash
python scripts/05_reword_clauses.py --edits data/edits.parquet --models MODELS --out data
python scripts/06_build_practice_set.py --edits data/edits.parquet --vitaminc VITAMINC \
    --iterater ITERATER --paws PAWS --reworded data/reworded.parquet \
    --substituted data/substituted.parquet --synthetic-count 14000 --out data/practice.parquet
```

## 7. AI training clauses

```bash
python scripts/07_find_ai_clauses.py --archive ARCHIVE --out data/ai_clauses.parquet
```

## 8 to 10. Train, export, evaluate

`data/unfair_tos` and `data/opp115` hold the UNFAIR-ToS files of
[LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue) and the OPP-115 files of
[PrivacyGLUE](https://github.com/infsys-lab/privacy-glue) as `train`, `validation` and `test`
Parquet files.

Three models are downloaded from Hugging Face on the first run: the tiny entailment model
`MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33` that becomes the product, and the two teachers
`nlpaueb/legal-bert-small-uncased` and `cross-encoder/nli-deberta-v3-xsmall`.

```bash
python scripts/08_train.py practice teachers ablation student tags
python scripts/09_export.py
python scripts/10_evaluate.py --baselines data/baseline_scores.parquet
```

## 11 to 13. Findings and the demo's data

```bash
python scripts/11_score_archive.py --edits data/edits.parquet --out data/edit_scores.parquet
python scripts/12_analyse.py --data data --archive ARCHIVE --out results/findings.json
python scripts/13_build_web_data.py --data data
```
