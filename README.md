# Document Sensitivity Classification
*Context utilisation, security-aware evaluation and contextual inference*

A warning on the first page can make a synthetic memo easy to classify. A restriction buried in an appendix or scattered across clauses makes the same problem less straightforward. This study asks how much of a document a classifier needs, how much the benchmark rewards familiar wording, and whether access to more context changes the risk of assigning an overly permissive class.

We start with SensDoc, a bilingual benchmark for comparing encoder context length, document chunking and leakage-controlled splits. That benchmark gives us a common starting point for studying how context makes information sensitive, how to make decisions when errors carry different costs, and which findings generalise across datasets.

Beyond comparing individual classifiers, we want to know when to trust their predictions and whether complementary models can make sensitivity decisions more reliable.

We use the English and French business documents released by Ndiaye, Hamdi, Mokhtari and Ghamri-Doudane with *Refining Sensitive Document Classification: Introducing an Enhanced Dataset Proposal* (IEEE SMC 2024). The supplied classes describe progressively more restrictive sharing: **public**, **internal**, **confidential** and **restricted**. The paper reports Cohen’s κ of 0.498 between in-domain and out-of-domain annotators on a human-reviewed sample. Our experiments use the supplied synthetic labels. [Paper](https://doi.org/10.1109/SMC54092.2024.10831852) · [SensDoc dataset and citation](https://huggingface.co/datasets/mouhamet/sensDoc)

### Research at a glance

| Stage | Research question | Status |
| --- | --- | --- |
| 1.x | What does SensDoc measure, and how much source context fits? | [Dataset and chunking studies](#1-from-the-release-to-an-exploratory-dataset) complete |
| 2.1 | How do individual encoders perform across context and split choices? | 96/96 production runs verified |
| 2.2 | Which performance differences are supported, and what do they cost? | [Paired comparisons](notebooks/2.2-model-comparison.ipynb) complete |
| 2.3 | Can calibration and complementary models reduce consequential errors? | [Exploratory policy analysis](notebooks/2.3-decision-policies.ipynb) complete |
| 2.1 extension | What happens when we train with different evidence pools and heads? | 243/243 additional clean fits and evaluations complete |
| 2.4 | Can policies learned on grouped out-of-fold predictions transfer to reserved assessment? | 388/388 OOF/refit fits evaluated; 2,614 development comparisons and 58 frozen policies evaluated |
| 2.5 | Do saved chunk predictions suggest local evidence dilution or opportunities for escalation? | [Historical diagnostics](notebooks/2.5-chunk-aggregation-analysis.ipynb) complete |
| 2.6 | Which corpus properties explain errors and policy transfer? | [Dataset/error analysis](notebooks/2.6-dataset-and-error-analysis.ipynb) and [scientific synthesis](scratchpad/notes/2.5-adaptive-sensitivity-results-and-research-directions.md) |
| Later | Can models explain contextual sensitivity, specialise or transfer across corpora? | [Research directions](#8-research-roadmap) planned |

### What the completed study shows

More context helps some documents, but it does not produce a reliable overall gain across the 17 mean-logit controls after correction. The validation-nominated BERT semantic hierarchy reaches **0.9144 ± 0.0051 macro F1**, competes with native mmBERT, and exceeds the tested native Longformer by **4.73 F1 points [2.97, 6.57]**. The BERT–mmBERT interval remains inconclusive; similar point scores do not establish equivalence.

The decision objective changes the useful operating point. On 633 reserved assessment documents, the original development-selected policies give:

| Frozen choice | Macro F1 | Mean asymmetric cost | Severe underclassification | Overclassification |
| --- | ---: | ---: | ---: | ---: |
| Strongest development-selected individual, native mmBERT | 0.9071 | 0.4961 | 2.05% | 3.48% |
| Five-model F1-selected average | 0.9347 | 0.2575 | 0.79% | 3.16% |
| Five-model cost-selected stacker | 0.9161 | 0.1611 | 0.00% | 6.32% |
| Two-call risk gate | 0.8824 | 0.2148 | 0.16% | 10.11% |
| Two-call utility router | 0.8564 | 0.2291 | 0.00% | 12.48% |

Against the strongest individual, the cost-selected stacker reduces the reference research cost by **67.5%**, with a paired family interval of **−0.509 to −0.180** and adjusted p = 0.0048. It pays for five predictions and increases unnecessary restriction. Its F1 interval does not establish a half-point non-inferiority margin. The F1 average's gain has a positive conditional interval but narrowly misses its selected-family multiplicity correction (adjusted p = 0.0552). The learned utility system does not establish an advantage over the simpler risk gate. These are objective-specific results under an assumed quadratic cost, not a deployment guarantee.

There is also a consequential implementation finding. **All 90 fixed ordinal fits omit internal and confidential from their argmax predictions at the macro-F1-selected checkpoint.** The learned thresholds remain too closely spaced for either middle class to become the most probable class. Notebook 2.5 proves that restriction and diagnoses alternative rules on OOF development only. These results document the current head/training/decision failure; they cannot support a general conclusion against ordinal learning. None of the 58 originally frozen policies uses an ordinal configuration.

A fixed lexical classifier already reaches **0.8795 F1**. The stronger encoder retains a paired advantage, while terminology position explains part of the context pattern: full mmBERT helps markedly when supplied-class wording is beyond the truncation boundary. Those are retrospective associations with label-conditioned cues. SensDoc still lacks validated spans establishing what the decisive sensitivity evidence is.

The full audit covers **727 completed encoder jobs**, including the 96 historical runs, 243 fixed extensions and 388 OOF/refits, plus **2,614 development comparisons and 58 frozen policies**. All held-out policy metrics and exact call traces reproduce. Existing-suite training and policy operations remaining are **zero**. New development-only diagnoses stay separate from the original freeze.

[Scientific findings, uncertainty and ranked research recommendations](scratchpad/notes/2.5-adaptive-sensitivity-results-and-research-directions.md) · [Complete 97-configuration tables](notebooks/2.0-baseline-analysis.ipynb) · [Dataset and error explanations](notebooks/2.6-dataset-and-error-analysis.ipynb)

![Completed encoder, context and aggregation results](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-extended-macro-f1.png)

*Three-seed means on the shared clean test population. The ordinal panels have the diagnosed mode restriction. Head/loss and cross-chunk representation changes are kept explicit in the matched analysis.*

![Development-to-assessment and test transfer of the original frozen policies](notebooks/figures/2.4-oof-policy-learning/2.4-oof-policy-learning-policy-transfer.png)

*All 58 original policies, with dependent candidates and changing fitting/cohort composition. Reserved assessment provides the stronger within-study transfer check; the supplied test had already been studied.*

### What makes the same information sensitive?

We distinguish **explicit** evidence stated in one span, **compositional** evidence
that emerges when several facts are combined, **inferential** evidence obtained
with permitted outside information, and **contextual** disclosure whose appropriateness depends
on policy, audience, destination and purpose. Authorisation changes the
disclosure decision while intrinsic document sensitivity can stay fixed. An unreleased
number can be explicit. A project alias, milestone and dependency can jointly
reveal a plan. The same document may be suitable for an authorised partner
review and unsuitable for public release.

We distinguish estimating sensitivity $p(y\mid x,E)$ for document $x$ and
permitted evidence $E$ from choosing a disclosure action under loss
$L(y,b,c)$ for action $b$ and policy context $c$. SensDoc supplies an implicit
classification policy and the classifier receives only $x$. The labels support ordinal
document classification. Evidence mechanisms, policy changes and external
inference need separate evaluation.
[Evidence mechanisms and examples](scratchpad/notes/2.4-adaptive-sensitivity-research-report.md)

![Illustrative examples of explicit, compositional, inferential and contextual sensitivity](notebooks/figures/2.4-oof-policy-learning/2.4-oof-policy-learning-sensitivity-mechanisms.png)

## 1. From the release to an exploratory dataset

[Notebook 1.0](notebooks/1.0-data-transform.ipynb) verifies the lossless JSON records against the release’s 3,264 training and 816 test text files. The conversion script preserves source text and line endings and derives stable IDs from release-relative filenames. Filename metadata records the supplied class, language, generator and optional guideline flag. Only the document text goes into the classifiers or chunkers.

[Notebook 1.1](notebooks/1.1-data-explorer.ipynb) checks the source distributions first. The generators supply 1,020 documents each. The combined language counts are close, at 2,031 English and 2,049 French, while class counts range from 988 public to 1,103 confidential. The supplied test split contains 204 documents per class.

![Source document counts stacked by supplied split for class, language and generating model](notebooks/figures/1.1-data-explorer/1.1-data-explorer-dataset-distributions.png)

### Context length and lexical shortcuts

We measure untruncated lengths with each encoder’s own tokenizer, including special tokens. The five-panel grid locates the 512-token control relative to each distribution. The full-range cumulative plots show what fits under Longformer’s 4,096-token and mmBERT’s 8,192-token native caps. The longest observed inputs under those tokenizers are 1,619 and 2,707 tokens, respectively. Their native runs can cover every document in this corpus.

![Token-length distributions for five encoders with the 512-token control and a 1,500-plus overflow bin](notebooks/figures/1.1-data-explorer/1.1-data-explorer-token-distributions.png)

![Cumulative Longformer and mmBERT document coverage at 512 tokens and each native context limit](notebooks/figures/1.1-data-explorer/1.1-data-explorer-context-coverage.png)

The lexical analysis counts explicit class-word families in both languages and checks whether other class families appear alongside them. A simple fixed rule covered 521 of 816 test documents and achieved 72.36% accuracy among those it covered, with 46.20% accuracy across the whole test set. This gives a concrete shortcut to look for in model errors. Several families can occur in the same document, and their presence has different implications depending on how they are used.

![Frequency of supplied class terms, other class terms, ambiguous mentions and formatting](notebooks/figures/1.1-data-explorer/1.1-data-explorer-class-vocabulary.png)

## 2. What counts as overlapping evidence?

[Notebook 1.2](notebooks/1.2-overlap-analysis.ipynb) compares normalised text equality and shared five-word shingles. It reports 612 pairs, including 162 across train and test, 428 within training and 22 within test. The 33 byte-identical cross-split pairs involve 22 unique test documents. We individually reviewed 114 candidates. The remaining reported pairs provide overlap evidence without individual decisions.

![Reported pairs by split and the strongest cross-split overlap per affected document](notebooks/figures/1.2-overlap-analysis/1.2-overlap-analysis-overlap-severity.png)

Directional containment divides shared shingles by a document’s own shingle count. A short excerpt can therefore look highly similar in one direction. Reciprocal containment and multiset Jaccard penalise the missing material differently. Comparing those scores with the shorter-to-longer word-count ratio helps distinguish substantive matches from fragments. Metadata also gives context. In the exported train–test pairs, labels agree in 150 of 162, languages in all 162 and generators in 107. These are pair counts.

![Shorter-to-longer word-count ratio against maximum and minimum directional containment](notebooks/figures/1.2-overlap-analysis/1.2-overlap-analysis-length-similarity.png)

![Class, language and generator agreement for reported pairs](notebooks/figures/1.2-overlap-analysis/1.2-overlap-analysis-metadata-agreement.png)

![Affected train and test record counts across overlap thresholds and length filters](notebooks/figures/1.2-overlap-analysis/1.2-overlap-analysis-threshold-sensitivity.png)

The identical sales reports are each 200 words and have 100% overlap. Including the training copy would let the model see the exact held-out text. The 343- and 309-word French marketing plans have 56.05% test-to-train containment and a 90.09% length ratio, but give substantially different marketing strategies, so both remain. The seven-word health and safety title has 66.67% test-to-train containment against a 444-word document, at a 1.58% length ratio. The shared generic heading is weak evidence that the underlying documents are revisions of each other.

![Paired word-count bars for the three examples with test-to-train containment and word-length similarity](notebooks/figures/1.2-overlap-analysis/1.2-overlap-analysis-document-examples.png)

### The leakage-controlled protocol

| Candidate policy | Training records removed |
| --- | ---: |
| Exact or normalised equality | 86 |
| Historical containment | 99 |
| Reciprocal containment | 95 |
| Multiset Jaccard | 94 |
| Normalised equality plus contextually reviewed revisions | **103** |

The approved rule uses normalised equality and 56 reviewed revision links. Accepted links define families. The clean pool excludes 50 training records from families touching test, 50 redundant equivalent copies, and three conflicting-label equivalent records. Same-label equivalent training-only families keep one representative. Substantive revisions kept within the training pool stay grouped for fitting and validation. The split preserves all 816 supplied test records, including 11 multi-document families used for paired uncertainty estimates.

![Alternative exclusion policies, reasons for 103 exclusions and the approved clean partitions](notebooks/figures/1.2-overlap-analysis/1.2-overlap-analysis-cleaning-strategies.png)

| Protocol | Fitting | Validation | Test |
| --- | ---: | ---: | ---: |
| Original | 2,938 | 326 | 816 |
| Clean | 2,845 | 316 | 816 |

The clean protocol contains **3,977** records. Of 103 exclusions, 86 are English (5.27% of the English training pool) and 17 French (1.04%). Vicuna13syn accounts for 88 (10.80% of its pool), Vicuna for 15 (1.81%), and the GPT-4 generators for none. This composition change matters when comparing the protocols. The rule leaves 83 reported lexical pairs across the supplied splits, including excerpts and templates. The clean comparison measures sensitivity to the approved exclusion policy, with residual overlap still possible. [Cleaning manifest](data/sensDoc/audit/cleaning-manifest.json)

![Before-and-after training composition and exclusion rates by class, language, generator and BERT token-length bin](notebooks/figures/1.2-overlap-analysis/1.2-overlap-analysis-removal-rates.png)

## 3. Covering the full source

[Notebook 1.3](notebooks/1.3-chunking-analysis.ipynb) compares three lossless ways to divide a document into inputs that fit all three short-context encoders.

| Strategy | Boundary rule |
| --- | --- |
| Document structure | Use layout cues for headings, paragraphs, lists, tables and signatures, then pack within the token budget. |
| Semantic · BGE-M3 | Use contextual embeddings of adjacent text units and break at unusually high within-document distances. |
| LLM · Gemma | Ask Gemma for boundary indices over numbered text units, validate the response and use deterministic boundaries when validation fails. |

Gemma corrective requests recovered 10 of 15 training fallbacks and six of seven test fallbacks. Five training texts and one test text kept their deterministic slices after boundary-order or coverage errors. Both protocols reuse the same segmentation for identical texts. [Fallback retry audit](data/sensDoc/audit/llm-fallback-retries.json)

![Chunk counts, input sizes, very short inputs and remaining fallbacks in the clean protocol](notebooks/figures/1.3-chunking-analysis/1.3-chunking-analysis-chunk-distributions.png)

The English handbook gives **19 / 10 / 20** structure, semantic and Gemma chunks. Structure usually keeps headings with their first subsections, while separators can become standalone inputs. Semantic chunking can split a numbered heading after its marker. Gemma follows many topical transitions but sometimes creates a second cut immediately after a section number. In the English agreement (**6 / 4 / 3**), Gemma preserves the signatures together. In the French handbook it tends to keep major headings with their paragraphs, while structure and semantic chunking each separate one equipment heading from its text. Some corrected outputs keep invoice terms and cash-flow sections together, while a recovered French memo still divides a budget heading from its first bullet.

![Source-position timelines for short, structured and prose fitting documents in English and French](notebooks/figures/1.3-chunking-analysis/1.3-chunking-analysis-segmentation-examples.png)

All three reconstruct the source exactly. Their boundaries decide which evidence reaches an encoder together. The classifier averages chunk logits before the document-level loss, so a six-token heading has the same pooling weight as a long chunk. The completed encoder comparison tests where that extra source coverage helps, using each encoder’s own truncated run as a control.

## 4. Encoder study and evaluation

The **16 configurations** below each run under both protocols with seeds 1729, 6174 and 8191, for 96 production runs. The first 512 tokens form the common control. BERT, XLM-R and mDeBERTa can additionally consume every source token through short chunks. Longformer and mmBERT can additionally consume the source in one input. These cross-encoder comparisons also reflect differences in architecture, tokenization and pretraining.

| Encoder | 512-token control | Document-structure chunks | Semantic chunks | Gemma chunks | Native full context |
| --- | :---: | :---: | :---: | :---: | :---: |
| BERT | ✓ | ✓ | ✓ | ✓ | |
| XLM-R | ✓ | ✓ | ✓ | ✓ | |
| mDeBERTa | ✓ | ✓ | ✓ | ✓ | |
| Longformer | ✓ | | | | 4,096 |
| mmBERT | ✓ | | | | 8,192 |

Each run uses categorical cross-entropy, AdamW at 2e−5, BF16 autocast on the A40 and an effective batch of eight documents. Training has a ten-epoch cap and stops after three epochs without meaningful improvement in either validation macro F1 or negative log likelihood (NLL). Three checkpoint tracks preserve the earliest strictly best epoch by macro F1, NLL and realised asymmetric cost. The primary track uses validation macro F1 and argmax predictions.

| Evaluation view | Question |
| --- | --- |
| Conventional | Do accuracy, macro/micro/weighted precision, recall and F1 agree about performance? |
| Ordinal | How far apart are the predicted and supplied classes? We use quadratic-weighted κ, ordinal absolute and squared errors, and adjacent versus multilevel errors. |
| Security-oriented | How often is a document underclassified, especially by two or more ranks? We also measure overclassification, confidential/restricted recall and realised cost. |
| Calibration | Do predicted confidences match outcomes? NLL, multiclass Brier, expected calibration error and reliability plots address this from different angles. |
| Efficiency | How much of the source is processed, and what are throughput, time per document and peak GPU memory? |

The asymmetric cost squares the distance between label ranks and triples the cost of understating sensitivity. It makes the preference explicit and leaves argmax decisions intact. [Notebook 2.0](notebooks/2.0-baseline-analysis.ipynb) compares errors by class, language, generator and document length. It uses paired bootstrapping over accepted test families to compare protocols on the same documents.

### Configuration selection

Each protocol must finish all 48 training runs before freezing its validation-based configuration rankings. Rankings compare the three seeds along the checkpoint tracks and report the frontier that maximises macro F1 and minimises realised cost. A configuration is dominated when another matches or improves both objectives and strictly improves at least one. Test runs evaluate frozen selections. The verified results include paired differences, learning curves, confusion matrices and reliability plots. [Aggregate validation selection](outputs/publication/model-selection.json)

## 5. Results and reference points

The paper’s Table III reports the following precision / recall / F1 percentages. The paper does not specify their averaging. [Published reference JSON](outputs/baseline/legacy/paper-results.json)

| Paper method | Dataset I | Dataset II | Dataset III |
| --- | --- | --- | --- |
| Clustering | 27 / 27 / 27 | 29.3 / 27.2 / 28.1 | 29.07 / 26.88 / 27.90 |
| BiLSTM | 62.9 / 62.5 / 62.7 | 57.4 / 57.3 / 57.3 | 64.90 / 64.80 / 64.90 |
| BERT | 81.7 / 81.6 / 81.6 | 86.5 / 86.2 / 86.3 | 90.80 / 90.80 / 90.80 |

Earlier local runs used seed 42, five epochs, an RTX A6000 and a different validation split. Their macro scores and timings give historical context for the encoder study. The paired original-versus-clean comparison uses the frozen production protocols above. [Historical reference JSON](outputs/baseline/legacy/historical-results.json)

| Encoder | Cap | Macro precision | Macro recall | Macro F1 | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| BERT | 512 | 88.15% | 88.11% | 88.10% | 3.4 min |
| XLM-R | 512 | 84.38% | 84.44% | 84.39% | 4.5 min |
| mmBERT | 512 | 91.61% | 91.54% | 91.55% | 5.6 min |
| mmBERT | 8,192 | 93.87% | 93.63% | 93.66% | 28.5 min |

![Historical seed-42 macro F1 and five-epoch wall times](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-historical-results.png)

### Production comparison

Quadratic weighted kappa (QWK) compares squared ordinal disagreement
with the disagreement expected from the class marginals. Severe
underclassification counts predictions at least two classes below the
supplied label and uses all test documents as the denominator.

<!-- BEGIN: BASELINE RESULTS -->

**Production status.** 96/96 runs trained, 96/96 evaluated.

Tables use the validation macro-F1 checkpoint for each seed. Scores are means with sample standard deviations across available seeds.

#### Original protocol

| Encoder | Context | Seeds | Macro F1 | QWK | Severe underclassification |
| --- | --- | ---: | ---: | ---: | ---: |
| BERT | `truncated` | 3/3 | 91.03 ± 0.81% | 0.91 ± 0.01 | 1.31 ± 0.26% |
| BERT | `doc-structure-chunks` | 3/3 | 90.32 ± 0.46% | 0.90 ± 0.02 | 1.47 ± 0.86% |
| BERT | `semantic-chunks` | 3/3 | 92.55 ± 0.36% | 0.92 ± 0.00 | 1.27 ± 0.31% |
| BERT | `llm-chunks` | 3/3 | 90.15 ± 1.35% | 0.90 ± 0.01 | 1.63 ± 0.58% |
| XLM-R | `truncated` | 3/3 | 87.41 ± 1.25% | 0.90 ± 0.01 | 2.66 ± 0.28% |
| XLM-R | `doc-structure-chunks` | 3/3 | 87.05 ± 1.49% | 0.88 ± 0.02 | 2.86 ± 0.31% |
| XLM-R | `semantic-chunks` | 3/3 | 88.54 ± 0.14% | 0.89 ± 0.01 | 2.08 ± 0.32% |
| XLM-R | `llm-chunks` | 3/3 | 87.49 ± 0.79% | 0.87 ± 0.01 | 3.23 ± 0.26% |
| mDeBERTa | `truncated` | 3/3 | 86.84 ± 1.70% | 0.90 ± 0.02 | 2.08 ± 0.42% |
| mDeBERTa | `doc-structure-chunks` | 3/3 | 85.09 ± 1.52% | 0.87 ± 0.02 | 2.61 ± 0.50% |
| mDeBERTa | `semantic-chunks` | 3/3 | 88.64 ± 1.05% | 0.90 ± 0.02 | 1.88 ± 0.50% |
| mDeBERTa | `llm-chunks` | 3/3 | 88.15 ± 2.37% | 0.90 ± 0.02 | 1.84 ± 0.77% |
| Longformer | `truncated` | 3/3 | 86.96 ± 0.48% | 0.87 ± 0.01 | 2.74 ± 0.67% |
| Longformer | `full-context` | 3/3 | 88.16 ± 0.89% | 0.89 ± 0.01 | 2.29 ± 0.14% |
| mmBERT | `truncated` | 3/3 | 91.35 ± 0.59% | 0.92 ± 0.00 | 1.55 ± 0.72% |
| mmBERT | `full-context` | 3/3 | 93.19 ± 1.01% | 0.94 ± 0.00 | 1.18 ± 0.51% |

[Aggregate original results](outputs/publication/original-results.json)

![Original protocol performance grid](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-original-results.png)

#### Clean protocol

| Encoder | Context | Seeds | Macro F1 | QWK | Severe underclassification |
| --- | --- | ---: | ---: | ---: | ---: |
| BERT | `truncated` | 3/3 | 90.63 ± 1.01% | 0.92 ± 0.01 | 1.43 ± 0.07% |
| BERT | `doc-structure-chunks` | 3/3 | 89.52 ± 0.57% | 0.89 ± 0.00 | 1.76 ± 0.43% |
| BERT | `semantic-chunks` | 3/3 | 91.37 ± 0.82% | 0.91 ± 0.01 | 1.72 ± 0.21% |
| BERT | `llm-chunks` | 3/3 | 89.80 ± 0.37% | 0.89 ± 0.01 | 1.51 ± 0.43% |
| XLM-R | `truncated` | 3/3 | 85.83 ± 1.27% | 0.88 ± 0.02 | 2.66 ± 0.55% |
| XLM-R | `doc-structure-chunks` | 3/3 | 83.83 ± 0.81% | 0.84 ± 0.02 | 3.39 ± 0.60% |
| XLM-R | `semantic-chunks` | 3/3 | 86.17 ± 1.28% | 0.86 ± 0.00 | 2.61 ± 0.80% |
| XLM-R | `llm-chunks` | 3/3 | 85.55 ± 1.67% | 0.85 ± 0.01 | 3.51 ± 0.43% |
| mDeBERTa | `truncated` | 3/3 | 86.09 ± 1.63% | 0.90 ± 0.01 | 1.96 ± 0.37% |
| mDeBERTa | `doc-structure-chunks` | 3/3 | 85.35 ± 0.88% | 0.87 ± 0.02 | 2.90 ± 0.67% |
| mDeBERTa | `semantic-chunks` | 3/3 | 88.18 ± 0.07% | 0.90 ± 0.01 | 1.76 ± 0.26% |
| mDeBERTa | `llm-chunks` | 3/3 | 85.61 ± 1.05% | 0.88 ± 0.02 | 2.33 ± 0.44% |
| Longformer | `truncated` | 3/3 | 83.81 ± 1.35% | 0.84 ± 0.02 | 3.27 ± 0.55% |
| Longformer | `full-context` | 3/3 | 86.70 ± 0.78% | 0.87 ± 0.01 | 2.70 ± 0.21% |
| mmBERT | `truncated` | 3/3 | 91.45 ± 1.04% | 0.92 ± 0.02 | 1.63 ± 0.60% |
| mmBERT | `full-context` | 3/3 | 91.21 ± 0.47% | 0.91 ± 0.01 | 1.76 ± 0.62% |

[Aggregate clean results](outputs/publication/clean-results.json)

![Clean protocol performance grid](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-clean-results.png)

![Validation-nominated learning curves](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-learning-curves.png)

![Confusion and calibration](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-confusion-and-calibration.png)

![Paired original and clean differences](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-paired-protocol-differences.png)

![Validation macro-F1 and cost Pareto frontiers](notebooks/figures/2.0-baseline-analysis/2.0-baseline-analysis-pareto-frontier.png)

<!-- END: BASELINE RESULTS -->

*Both validation Pareto panels use the same scales. Whiskers show one
sample standard deviation across three fitted seeds. The outlined
configurations are the non-dominated means on these two outcomes.*

### What the completed experiments show

On the leakage-controlled split, truncated mmBERT led the primary checkpoint
track in macro F1 (0.915), while truncated BERT had the lowest mean asymmetric
cost (0.401 per document) and semantic BERT the lowest negative log likelihood
(0.404). None of the 11 clean context-versus-truncation comparisons survived
multiple-comparison correction. Five of the 16 matched clean–original F1
comparisons did, all with lower scores on clean. Decreases were larger among
the 39 documents from previously accepted cross-split families, with wide
intervals. The protocols also differ in fitting and validation membership.
A Holm-adjusted result above 0.05 leaves the contrast unresolved.
To claim practical equivalence, we would require the whole 95% paired
family-bootstrap interval to fit inside the proposed relevance band.
[Paired comparisons and compute](notebooks/2.2-model-comparison.ipynb)

![Clean validation and test quality against training and inference compute](notebooks/figures/2.2-model-comparison/2.2-model-comparison-quality-compute.png)

### Exploratory security-aware decisions

Simple probability averaging across the first two validation-selected
models raised test macro F1 from 0.898 to 0.923 and reduced mean cost
from 0.501 to 0.325. Calibrated minimum-risk decisions cut severe
underclassification further while increasing overclassification. The
learned policies used the same development cohort as base checkpoint
selection. The completed group-aware out-of-fold study below tests transfer to a reserved
assessment cohort. These earlier results retain their exploratory status.
[Decision analysis](notebooks/2.3-decision-policies.ipynb) · [Scientific report and pilot proposal](scratchpad/notes/2.2-baseline-research-report.md)

![Test performance as models are added in a fixed validation-selected order](notebooks/figures/2.3-decision-policies/2.3-decision-policies-classifier-increments.png)


### Evidence aggregation and adaptive decisions

With arithmetic mean-logit pooling, ten chunks contribute equally. In the
historical clean runs, the mean gap between highest chunk and document
restricted probability increased from **0.161** on 2–4 chunks to **0.328** on
five or more. Replacing the combined output with maximum cumulative evidence
lowered severe underclassification from **2.39% to 0.94%** and raised raw cost
from **0.650 to 0.958**. The comparison averages nine chunked encoder and
context combinations over three seeds, using the same mean-logit checkpoints
on the 816 supplied test documents. Overclassification rose from **5.42% to
26.13%** and macro F1 fell from **0.873 to 0.706**. A high chunk score flags a
case for evidence auditing. It can also be a false alarm whose effect is
amplified by maximum pooling. The completed matched-training comparison is
reported in the updated notebook and scientific synthesis.
[Historical aggregation analysis](notebooks/2.5-chunk-aggregation-analysis.ipynb)

![Historical maximum chunk versus document restricted probability across clean encoder runs](notebooks/figures/2.5-chunk-aggregation-analysis/2.5-chunk-aggregation-analysis-chunk-document-gap.png)

![Illustrative comparison of six document pooling methods](notebooks/figures/2.5-chunk-aggregation-analysis/2.5-chunk-aggregation-analysis-pooling-mechanisms.png)

*Conceptual. Pooling can preserve a strong local signal or let evidence
interact across chunks. The matched clean suite tests these choices under
the same fitting splits, seeds and checkpoint criteria.*

The selective-escalation study in entity-targeted sentiment chose a risk
signal, routing fraction and corrective action. Here we write
$\pi=(m_0,g,s,r,a,f,d)$ for the initial classifier, context rule, current risk
signal, processing gate or budget, additional action, fusion of obtained
predictions, and final decision. A sequential policy may obtain another
representation or call another encoder if the expected reduction in
security cost justifies it. The gate uses observations already obtained.
We evaluate complete policies by macro F1, quadratic weighted kappa,
probability quality, realised cost and compute. We also examine constrained
underclassification and overclassification.
[Prior selective-escalation study](https://arxiv.org/abs/2611.02989) · [Policy and split design](notebooks/2.4-oof-policy-learning.ipynb)

## 6. Reproduction

The saved notebooks and PNGs give a reading path from dataset transformation through overlap, chunking and the baseline. For a full rerun, follow the cluster environment in [AGENTS.md](AGENTS.md). Extract the release’s `dataset_iii/train/` and `dataset_iii/test/` under `data/sensDoc/raw/` and place the paper PDF at `data/sensDoc/raw/paper.pdf`. Provide local tokenizer and encoder checkpoints and the BGE-M3 and Gemma resources. Exact reconstruction of the clean split also requires the locally held `data/sensDoc/audit/overlap/review.json` that matches the approved review checksum.

Set `BGE_GPU_UUID` to an available GPU and export `SENSDOC_GEMMA_BASE` for the approved local Gemma endpoint before preprocessing.

```bash
python scripts/1.0-data-transform.py
python scripts/1.1-tokenizer-audit.py
python scripts/1.2-find-overlap.py --freeze
python scripts/1.3-chunking.py --strategy doc-structure-chunks --resume
CUDA_VISIBLE_DEVICES="$BGE_GPU_UUID" python scripts/1.3-chunking.py --strategy semantic-chunks --resume
python scripts/1.3-chunking.py --strategy llm-chunks --resume
python tests/test_baseline.py
python scripts/2.1-training-encoders.py manifest
# On a completed historical benchmark, verify canonical aliases and frozen results.
python scripts/2.1-training-encoders.py migrate-baseline --check
```

Use `--validate-only` on each chunk strategy to verify source reconstruction and token budgets. The targeted Gemma repair mode is `--strategy llm-chunks --retry-fallbacks --max-retries 3`. If it changes artifact fingerprints before production starts, use `manifest --replace-pending` on the training entry point and refresh the smoke benchmark.

From an existing four-GPU allocation with all devices free, run the launcher below. The Bash queue uses the same worker commands, process handling and progress reporting for both modes. It trains the cohort, freezes validation-only selections, evaluates the selected checkpoints and verifies retention. Smoke uses isolated fitting, validation and evaluation fixtures derived from the supplied training data. Its manifest, ledger, logs and checkpoint artifacts are under `outputs/baseline-smoke/runs/`. Add `--dry-run` to print the resolved run identities and commands.

Repeating smoke for the same completed manifest verifies the saved artifacts and skips the workers. The verified benchmark and launch summary retain their original timings. The latest invocation is recorded in `_last-launch-summary.json`.

The launch terminal prints progress snapshots. Production worker events are also appended to
`outputs/baseline/{original,clean}/_progress.log`. Each run directory has a `progress.log`
and separate launcher logs for training and evaluation. The latest snapshot is in
`outputs/baseline/_progress.json`.

From a second terminal at the project root, run the live dashboard. Use an explicit `--root`
to select a particular run directory.

```bash
python -m scripts.sensdoc.progress                 # Production
python -m scripts.sensdoc.progress --smoke          # Most recently updated smoke run
python -m scripts.sensdoc.progress --suite full     # Fixed extension, OOF encoders, and policies
```

Use the same suite as the launch chain. The suite view reads the saved ledgers
and worker snapshots. It counts new fixed-split fits and OOF fits separately
and shows policy milestones when their result files are saved. Add `--once`
for a single snapshot.

For a fresh smoke run with the same configuration, add `--smoke-root outputs/baseline-smoke/<new-directory>`
to the launcher command. To continue production after a Slurm allocation ends, attach to the
next allocation and run the same production command with `--resume`. Choose `--gpus` for the
new allocation. Interrupted training resumes from the latest saved epoch checkpoint.

```bash
bash slurm/2.1-training-encoders.sh --protocol both --model all --strategy all --gpus 0,1,2,3 --smoke
bash slurm/2.1-training-encoders.sh --suite baseline --protocol both --gpus 0,1,2,3 --phase all --resume
```

The published four-A40 benchmark measured all 16 configurations and five checkpoint reloads. Its wall-time estimates include training and evaluation. [Smoke summary](outputs/baseline-smoke/publication-smoke.json) · [Benchmark summary](outputs/baseline-smoke/publication-benchmark.json)

| Epoch cap | Central wall time | Conservative wall time |
| ---: | ---: | ---: |
| 5 | 10.08 h | 12.43 h |
| 7 | 13.30 h | 16.21 h |
| 10 | 18.11 h | 21.89 h |

The consolidated launcher's 32-path smoke completed training and evaluation on four A40s. Its refreshed ten-epoch estimate is 20.5 h central and 28.0 h conservative. Pass the verified smoke run's `benchmark-summary.json` to `--benchmark-summary` to use these measurements during preflight. [Verification notes](scratchpad/notes/1.0-baseline-notes.md)

Use `--phase train` followed by `--phase evaluate --resume` to review training before inference. The historical cohort uses 48 verified training runs per protocol. For the extension, evaluation waits for the full selected catalogue. Use `--resume` for interrupted runs and add `--retry-failed` to retry a recorded failure after reviewing its log. Predictions, chunk logits, provenance and checkpoints stay in the local experiment directories under the existing retention policy.

The Python entry point also supports a single training run in `outputs/baseline-single/`. Select one GPU from the active allocation.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/2.1-training-encoders.py --model bert --strategy semantic-chunks --protocol clean --seed 1729 --phase train --resume
```

After production, execute notebook 2.0 from a fresh kernel to save its outputs and PNGs, then run `python scripts/2.0-scoring.py --export-summary --update-readme`. The update touches only the marked results section. To publish a new smoke benchmark, pass its run directory to `--export-smoke --smoke-root`. [Publication and figure conventions](AGENTS.md)

### Reproduce the analyses

With the completed local production artifacts and the `absa` environment active, run:

```bash
python scripts/2.0-scoring.py status --catalogue core
python scripts/2.2-model-comparison.py analyse --canonical-paths
python scripts/2.3-decision-analysis.py fit
python scripts/2.3-decision-analysis.py evaluate
python scripts/2.4-oof-design.py --folds 3 --reserve-assessment --gpus 2
python scripts/2.4-oof-design.py --folds 5 --reserve-assessment --gpus 2
```

The analysis notebooks retain the aggregate outputs. The OOF design commands
write local fold plans without training models. The separate A6000 fixture
timing uses `python scripts/2.3-decision-analysis.py benchmark --devices 2`
inside a valid allocation with two idle GPUs.

### Evidence-aware encoder and policy runs

For an existing, verified baseline, run the migration once and verify
long-encoder token bounds. The migration adds canonical aliases to the
completed 96 runs and keeps their original paths and scientific identities.
The separate mmBERT cache subdivides any over-budget spans without
modifying the shared chunk files.

```bash
python scripts/2.1-training-encoders.py migrate-baseline
python scripts/2.1-training-encoders.py verify-chunk-caps
```

The core includes **198 new fixed-split fits**, followed by **328
out-of-fold and refit runs**. The hierarchy adds 45 fixed-split and 60
out-of-fold or refit runs. Scope and grouping are explicit. Both historical
protocols stay in the cumulative fixed-split catalogue, and all new
variants use the clean protocol. Use a valid allocation and check that
the listed GPU indices are idle before starting.

```bash
bash slurm/2.1-training-encoders.sh --protocol both --gpus 0,1 --phase all --resume &&
bash slurm/2.4-oof-policy-learning.sh --protocol clean --gpus 0,1 --phase encoders --resume &&
bash slurm/2.4-oof-policy-learning.sh --protocol clean --gpus 0,1 --phase policies --resume
```

Pass `--suite full` to each stage to include hierarchy. Append
`--dry-run` to the fixed and OOF encoder commands to inspect their
schedules without training. `--suite baseline` selects the historical
fixed-split cohort and the 16 historical configurations for newly fitted
OOF controls. The intermediate `--suite semantic` adds all 22 new
matched semantic configurations, with 66 fixed-split fits and 152 OOF/refit
fits. The historical, semantic, core and full scopes use the same underlying
run identities when a configuration and role is shared. Fixed-split groups
A–E can also be selected individually
with repeated `--group` flags. Use `--resume` after interruption and
add `--retry-failed` for a recorded worker failure after inspecting its log. The next allocation
can resume with the same scope and the visible GPU indices appropriate
to that task.

```bash
bash slurm/2.1-training-encoders.sh --suite core --group C --protocol clean --model bert --strategy semantic-chunks --aggregation smooth-evidence --benchmark-updates 3 --gpus 0 --phase all --smoke --resume
bash slurm/2.4-oof-policy-learning.sh --suite core --group C --protocol clean --model bert --strategy semantic-chunks --gpus 0 --phase encoders --smoke --resume
```

To exercise the policy phase on an isolated completed fixture, pass its
catalogue path as `--manifest`:

```bash
bash slurm/2.4-oof-policy-learning.sh --phase policies --suite core --gpus 0 --smoke --manifest "$fixture_manifest" --resume
```

A fixture catalogue is the `encoder-catalogue-*.json` printed by its
launcher in `outputs/baseline-smoke/runs/`. The bounded timing projection
can be refreshed from local verified H100 runs:

```bash
python scripts/2.4-oof-design.py --estimate-h100 outputs/oof-policy-learning/3-fold-assessment/split-manifest.json --gpus 2
```

Separate historical evidence diagnostics use
`python scripts/2.5-chunk-aggregation-analysis.py fit` followed by
`python scripts/2.5-chunk-aggregation-analysis.py evaluate`.
[Execution evidence and limitations](scratchpad/notes/2.4-adaptive-sensitivity-implementation.md)

## 7. Limitations and next questions

Synthetic labels and generator-specific wording may favour shortcuts. Human disagreement in the reference paper motivates close inspection of high-cost errors. The test set has already informed the overlap and vocabulary investigation, so follow-up hypotheses would benefit from a fresh benchmark. Changing the training composition can affect the protocol comparison alongside leakage control. The asymmetric weights encode a research preference about disclosure risk and should be revisited with domain stakeholders.

The production results show that F1 and severe underclassification can favour different configurations. Small subgroup sizes and the use of an already inspected test set limit what we can conclude about individual error patterns and transfer.

## 8. Research roadmap

The next priorities are independent validation, evidence annotation and matched deployment costs. The report proposes **320 documents** with two independent annotators and expert adjudication (about **170 person-hours**), followed by **40 counterfactual families** with roughly six human-validated variants each (a separate provisional **60–80 hours**). A representative sample and deliberately difficult challenge cases serve different purposes and will be reported separately.

GovSensitivity is a domain-relevant candidate whose access/licence terms need confirmation. TAB supports privacy-evidence localisation; ConfAIde and PrivacyLens support context-conditioned disclosure tasks. Their native labels do not map automatically to SensDoc's four ranks. MultiEURLEX, QASPER and MuSiQue offer auxiliary multilingual or evidence-composition tests. The [resource review and proposed annotation schema](scratchpad/notes/2.5-adaptive-sensitivity-results-and-research-directions.md#18-external-resources-evidence-annotation-and-counterfactual-evaluation) records sizes, licences, task differences and practical next steps.

A small frozen set of strong individual, static and adaptive choices should be tested under common call/time budgets and an explicit policy. A targeted ordinal experiment must first correct and validate the threshold scale/optimisation. Larger LLM, joint-expert, graph, distillation and reinforcement-learning studies remain conditional on a specific capability gap and suitable annotations. No new training programme is started by this analysis.

The benchmark covers 96 historical fits under
`mean-logits--categorical-linear--ce`. Each canonical path resolves to
the original frozen run ID, with its validation-selected checkpoint,
learning curves and saved predictions. Aggregate exports use this cohort.
The separately scoped fixed extension has 198 new clean fits in core and
243 in full, including hierarchical attention. Core OOF has 328 encoder
fits and assessment refits. Full OOF has 388. The full fixed extension and
OOF/refit study have completed, followed by 2,614 development policy
comparisons, 58 frozen policies and held-out evaluation. Six original H100
execution scenarios provide bounded measured costs.
[Coverage and design](notebooks/2.4-oof-policy-learning.ipynb)

![Conceptual roadmap from dataset integrity and encoder benchmarks through security-aware learning, contextual inference, interpretability, model routing, LLM adaptation and transfer](notebooks/figures/future-work/future-work-research-roadmap.png)

*Conceptual roadmap. Matched runs enable controlled comparisons of
aggregation, evidence preservation, context-conditioned competence,
policy transfer and quality–security–compute trade-offs.*

The completed adaptive study froze policies on group-aware out-of-fold
development predictions. It evaluated them on 633 reserved
documents using development-only encoder refits and reports descriptive
transfer to the 816 previously inspected test documents. For a cost
objective, we can write
$J(\pi)=\mathbb E[C(y,d_\pi(x))+\lambda T_\pi(x)]$,
with $T$ in seconds and $\lambda$ in raw cost units per second.
Extra context is worthwhile when the estimated cost saved exceeds
the incremental compute cost within the allowed call budget.
[Formal policy and stopping rule](scratchpad/notes/2.4-adaptive-sensitivity-research-report.md)

![Group-separated out-of-fold prediction, policy freeze, reserved assessment and test transfer](notebooks/figures/2.4-oof-policy-learning/2.4-oof-policy-learning-oof-assessment-workflow.png)

### Learning objectives, model selection and decision strategies

When do standard classification metrics reflect the consequences of assigning the wrong sensitivity level? We plan to compare cross-entropy with weighted, focal, ordinal and asymmetric cost-sensitive objectives. We’ll compare configurations on macro F1, probability calibration, ordinal agreement, underclassification risk and computational efficiency. The Pareto frontier can show which configurations offer different trade-offs and help us choose candidates for the next experiments.

The fixed-model experiments compare argmax and calibrated minimum-risk decisions, and the completed OOF study evaluates their policy transfer. The next checks are independent validation and calibration transfer. Confidence-based abstention or human review would require explicit review costs.

### Contextual sensitivity inference

What makes a document sensitive, and where does that evidence live? A detail that seems innocuous on its own can become sensitive when another detail gives it meaning. We want to study that interaction across sentences, sections, chunks and documents. In controlled evidence-combination experiments, we can compare each piece in isolation, the pieces together and matched counterfactuals that break the relationship between them.

We’ll also test whether heading attachment, chunk weighting and alternative aggregation methods help models retain evidence dispersed throughout a document. We can keep the underlying encoder fixed to isolate the effect of how the evidence is brought together.

![Conceptual example in which a staff roster and a separate pay-band table jointly reveal a person’s compensation band](notebooks/figures/future-work/future-work-contextual-inference.png)

*Illustrative example using invented evidence. Joining the two sources reveals a relationship that the study would test with controlled inputs.*

### Interpretability and counterfactual auditing

We want to know when predictions rely on explicit classification markings, recurring wording from a synthetic generator or evidence that bears on the sensitivity decision. We’ll explore SHAP, LIME, integrated gradients where appropriate, and sentence or chunk occlusion. These methods can nominate evidence for closer testing.

We can then mask or remove that evidence, keep only the nominated evidence, substitute details, paraphrase or reorder sections. We’ll test whether the evidence is sufficient, whether removing it changes the prediction, and whether predictions stay stable under changes that preserve meaning. Matched counterfactuals can also test whether a model responds consistently when the evidence itself changes. These checks give us a way to evaluate visually plausible explanations by measuring their faithfulness to model behaviour.

### Instance-level model competence and complementary classifiers

Can we learn which classifier, or combination of classifiers, to trust for a particular document? We’ll look at where individual models are competent by class, language and document length, and at what their confidence, calibration, uncertainty and disagreement tell us. Monte Carlo dropout and deep ensembles are candidates for estimating uncertainty.

The completed study compares independent classifiers, static fusion and two-call learned routing. A larger study can investigate class-dependent combinations and longer instance-level policies. Given the predictions, uncertainty, prior competence and potential misclassification cost, a policy could accept a prediction, combine predictions, consult another model, escalate for review or abstain. The original 58 policies were learned from group-aware out-of-fold predictions, frozen and tested on held-out documents. Additional policy development after inspecting these outcomes requires a future independent evaluation. Later, we may jointly fine-tune complementary experts with a learned gate to see whether they specialise more effectively than independently trained classifiers.

![Proposed routing architecture with multiple classifiers, their predictions and uncertainty, a learned decision model, and four possible actions](notebooks/figures/future-work/future-work-learned-routing.png)

*Proposed architecture. Escalation could send a document to another model or to a reviewer. Which policy works best is an empirical question.*

### Generative LLMs and specialised decision models

We plan to compare encoder classifiers, generative LLMs and specialised decision models under the same evaluation protocol. For the generative baseline, we’ll start with locally hosted Gemma 4 12B and compare zero-shot, few-shot and DSPy-optimised classification. Prompt and program optimisation will be evaluated separately from changes to model weights. [Gemma 4 12B model card](https://huggingface.co/google/gemma-4-12B) · [DSPy documentation](https://dspy.ai/)

We’ll begin the specialised comparison with GLiDE-9B and investigate its native decision interface. Where the supported training interfaces allow it, we’ll study supervised fine-tuning, distillation and reinforcement learning (RL) for classification, evidence-grounded reasoning and security-aware decisions. GLiDE returns probabilities for typed decisions and does not generate rationales. A separate generative model can propose evidence explanations for human-validated intervention tests. We’re also interested in whether a decision model can select, combine or escalate already available predictions under an explicit cost. [GLiDE-9B model card](https://huggingface.co/fastino/GLiDE-9B)

### Transfer learning and external generalisation

Which findings carry over to another corpus, domain or language? We’ll extend the study beyond SensDoc, comparing zero-shot transfer, supervised adaptation and joint training where the datasets support them. Sensitivity policies and annotation schemes can differ across datasets, so we’ll document how labels are aligned and evaluate transfer against each target dataset’s policy.

We’ll use fresh, independently held-out data wherever possible to test whether contextual evidence, model competence, calibration and decision policies generalise beyond SensDoc’s synthetic document-generation process.

The conceptual figures can be regenerated by running [the roadmap figures notebook](notebooks/future-work.ipynb).

### Dataset attribution and redistribution

SensDoc is credited to Mouhamet Latyr Ndiaye, Ahmed Hamdi, Amdjed Mokhtari and Yacine Ghamri-Doudane. The authors’ release is marked **CC BY-NC-SA 4.0**. Derived data here use lossless JSON conversion, overlap annotations, group-aware splits and segmentation. If shared, distribute the adapted dataset under the same license with attribution and these changes identified, for noncommercial use and without additional restrictions on licensed rights. Some synthetic records contain realistic contact or account details, so this repository keeps text-bearing data and full overlap reports local pending their review. [Dataset source](https://huggingface.co/datasets/mouhamet/sensDoc) · [License terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)
