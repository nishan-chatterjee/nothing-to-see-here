# Repository Layout

```text
nothing-to-see-here/
├── data/
│   └── sensDoc/
│       ├── audit/
│       │   ├── overlap/
│       │   │   ├── approval.json
│       │   │   └── review.json
│       │   ├── cleaning-manifest.json
│       │   ├── llm-fallback-retries.json
│       │   ├── overlap.json
│       │   └── tokenizer-lengths.json
│       ├── clean/
│       │   ├── complete/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── doc-structure-chunks/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── llm-chunks/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── semantic-chunks/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── chunking-manifest.json
│       │   └── split-manifest.json
│       ├── original/
│       │   ├── complete/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── doc-structure-chunks/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── llm-chunks/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── semantic-chunks/
│       │   │   ├── test.json
│       │   │   └── train.json
│       │   ├── chunking-manifest.json
│       │   └── split-manifest.json
│       └── raw/
│           ├── test/
│           ├── train/
│           └── paper.pdf
├── models/
│   ├── bert-base-multilingual-uncased/
│   ├── bge-m3/
│   ├── gemma4-12b/
│   ├── longformer-base/
│   ├── mdeberta-v3-base/
│   ├── mmBERT-base/
│   ├── nltk/ (empty)
│   └── xlm-roberta-base/
├── notebooks/
│   ├── figures/
│   │   ├── 1.1-data-explorer/
│   │   │   ├── 1.1-data-explorer-class-vocabulary.png
│   │   │   ├── 1.1-data-explorer-context-coverage.png
│   │   │   ├── 1.1-data-explorer-dataset-distributions.png
│   │   │   └── 1.1-data-explorer-token-distributions.png
│   │   ├── 1.2-overlap-analysis/
│   │   │   ├── 1.2-overlap-analysis-cleaning-strategies.png
│   │   │   ├── 1.2-overlap-analysis-document-examples.png
│   │   │   ├── 1.2-overlap-analysis-length-similarity.png
│   │   │   ├── 1.2-overlap-analysis-matched-length-distributions.png
│   │   │   ├── 1.2-overlap-analysis-metadata-agreement.png
│   │   │   ├── 1.2-overlap-analysis-overlap-severity.png
│   │   │   ├── 1.2-overlap-analysis-removal-rates.png
│   │   │   └── 1.2-overlap-analysis-threshold-sensitivity.png
│   │   ├── 1.3-chunking-analysis/
│   │   │   ├── 1.3-chunking-analysis-chunk-distributions.png
│   │   │   └── 1.3-chunking-analysis-segmentation-examples.png
│   │   ├── 2.0-baseline-analysis/
│   │   ├── 2.2-model-comparison/
│   │   ├── 2.3-decision-policies/
│   │   ├── 2.4-oof-policy-learning/
│   │   ├── 2.5-chunk-aggregation-analysis/
│   │   └── future-work/
│   ├── 1.0-data-transform.ipynb
│   ├── 1.1-data-explorer.ipynb
│   ├── 1.2-overlap-analysis.ipynb
│   ├── 1.3-chunking-analysis.ipynb
│   ├── 2.0-baseline-analysis.ipynb
│   ├── 2.2-model-comparison.ipynb
│   ├── 2.3-decision-policies.ipynb
│   ├── 2.4-oof-policy-learning.ipynb
│   ├── 2.5-chunk-aggregation-analysis.ipynb
│   └── future-work.ipynb
├── outputs/
│   ├── baseline/
│   │   ├── legacy/
│   │   │   ├── historical-results.json
│   │   │   └── paper-results.json
│   │   ├── manifest-history/
│   │   ├── _launcher.lock
│   │   ├── _manifest-status.json
│   │   └── experiment-manifest.json
│   ├── baseline-smoke/
│   │   ├── runs/
│   │   ├── benchmark-summary.json
│   │   ├── checks.log
│   │   ├── chunking.log
│   │   ├── launcher.log
│   │   ├── notebooks.log
│   │   ├── publication-benchmark.json
│   │   ├── publication-smoke.json
│   │   ├── resume.log
│   │   ├── smoke-verified.json
│   │   └── training.log
│   ├── encoder-chunk-compatibility/
│   ├── oof-policy-learning/
│   └── publication/
│       ├── clean-results.json
│       ├── content-review.tsv
│       ├── model-selection.json
│       ├── original-results.json
│       └── proposed-git-files.tsv
├── scratchpad/
│   ├── notes/
│   │   ├── 1.0-baseline-notes.md
│   │   ├── 2.2-analysis-implementation.md
│   │   ├── 2.2-baseline-research-report.md
│   │   ├── 2.4-adaptive-sensitivity-implementation.md
│   │   └── 2.4-adaptive-sensitivity-research-report.md
│   └── plans/
│       ├── 1.0-baseline-plan-v1.md
│       ├── 1.0-baseline-plan-v2.md
│       ├── 1.0-baseline-plan-v3.md
│       ├── 2.2-baseline-analysis-and-decision-policies.md
│       └── 2.4-adaptive-sensitivity-policy-extension.md
├── scripts/
│   ├── sensdoc/
│   │   ├── __init__.py
│   │   ├── data.py
│   │   ├── progress.py
│   │   ├── publication.py
│   │   └── scoring.py
│   ├── 0.1-repository-layout.py
│   ├── 1.0-data-transform.py
│   ├── 1.1-tokenizer-audit.py
│   ├── 1.2-find-overlap.py
│   ├── 1.3-chunking.py
│   ├── 2.0-scoring.py
│   ├── 2.1-training-encoders.py
│   ├── 2.2-model-comparison.py
│   ├── 2.3-decision-analysis.py
│   ├── 2.4-oof-design.py
│   ├── 2.4-oof-policy-learning.py
│   └── 2.5-chunk-aggregation-analysis.py
├── slurm/
│   ├── 2.1-training-encoders.sh
│   └── 2.4-oof-policy-learning.sh
├── tests/
│   ├── test_baseline.py
│   └── test_encoder_extension.py
├── .gitignore
├── AGENTS.md
├── LAYOUT.md
└── README.md
```

The encoder launcher creates `original/` and `clean/` beneath `outputs/baseline/` when production starts. The earlier Longformer launch and its logs, ledger and manifest are under `manifest-history/`. Each smoke cohort has its own manifest, logs and outputs under `outputs/baseline-smoke/runs/`.

Stage 2.2 verifies the stored runs and writes local paired and efficiency
analyses under `outputs/baseline-analysis/`. Stage 2.3 writes its frozen
policy, diagnostics and timing fixture under `outputs/decision-analysis/`.
Stage 2.4's planner writes group-aware fold designs under `outputs/oof-design/`.
These directories are local. The executed notebooks, selected PNGs and
publication JSON give the public aggregate results.

The frozen historical run IDs remain in `outputs/baseline/experiment-manifest.json`.
The receipt in `manifest-history/canonical-baseline-v1.json` maps each ID to
its `mean-logits--categorical-linear--ce` alias. Verify saved scores, curves,
predictions and checkpoint epochs through those aliases with
`python scripts/2.2-model-comparison.py verify --canonical-paths`.
The schema-3 fixed suites have their own manifests and ledgers. Check
coverage and available scores with `python scripts/2.0-scoring.py status --catalogue full`.
The separate assessment workflow under `outputs/oof-policy-learning/`
keeps its split, catalogue, refit and OOF artifacts local.

### Notebook and figure inventory

| Notebook | Exported PNGs | Subject |
| --- | ---: | --- |
| [1.0](notebooks/1.0-data-transform.ipynb) | 0 | Source and record verification |
| [1.1](notebooks/1.1-data-explorer.ipynb) | 4 | Dataset, vocabulary and tokenisation |
| [1.2](notebooks/1.2-overlap-analysis.ipynb) | 8 | Overlap, thresholds and approved splits |
| [1.3](notebooks/1.3-chunking-analysis.ipynb) | 2 | Chunk lengths, fallbacks and boundaries |
| [2.0](notebooks/2.0-baseline-analysis.ipynb) | 10 | Baselines, Pareto, selection and calibration |
| [2.2](notebooks/2.2-model-comparison.ipynb) | 10 | Paired comparisons, subgroup performance and compute |
| [2.3](notebooks/2.3-decision-policies.ipynb) | 9 | Decision rules, ensemble replay and policy design |
| [2.4](notebooks/2.4-oof-policy-learning.ipynb) | 11 | Sensitivity mechanisms, policy and assessment design |
| [2.5](notebooks/2.5-chunk-aggregation-analysis.ipynb) | 7 | Pooling, evidence, subgroup composition and gates |
| [2.6](notebooks/2.6-dataset-and-error-analysis.ipynb) | 4 | Dataset shortcuts, subgroup errors and conditional competence |
| [Research roadmap](notebooks/future-work.ipynb) | 3 | Research progression, inference and routing |

## Completed-cohort scientific synthesis

`scripts/2.6-research-analysis.py` audits the 339 cumulative fixed and 388 OOF/refit jobs, builds local aligned arrays, reports all 97 clean configurations and checkpoint tracks, evaluates matched factor contrasts, replays the original 58 frozen policies and studies aggregate dataset/error associations. Its actions are `audit`, `tables`, `matched`, `checkpoint-check`, `policies`, `dataset`, `ordinal` and `publish`. The last action exports reviewed aggregate schemas only.

`notebooks/2.6-dataset-and-error-analysis.ipynb` complements the updated 2.0–2.5 analyses with subgroup composition, a fixed lexical baseline and exploratory conditional competence. Its exported figures follow the existing notebook-stem convention. `outputs/research-analysis/` contains private caches and analysis receipts. The reviewed public numerical tables are `outputs/publication/extended-clean-results.json`, `adaptive-policy-results.json`, `matched-extension-comparisons.json` and `dataset-behaviour.json`.

The scientific narrative is in `scratchpad/notes/2.5-adaptive-sensitivity-results-and-research-directions.md`. Scope is versioned in `scratchpad/plans/2.5-comprehensive-scientific-analysis.md`; execution and publication checks are recorded separately in `scratchpad/notes/2.6-research-analysis-implementation.md`.

The `ordinal` action diagnoses the current threshold/mode restriction and writes separate development-only decision-rule diagnostics. It does not change checkpoints, the original policy freeze or trainer behaviour.
