# Project working guide

- Work on the remote cluster using `source /opt/easybuild/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh` followed by `conda activate absa` before running project Python or notebooks.
- Use an existing interactive Slurm allocation when available: inspect `squeue -u "$USER"`, then attach with `srun --jobid=<job-id> --overlap --pty bash`. Detach without terminating the allocation; do not kill the node with `exit`.
- Execute notebooks with outputs preserved when practical. Name notebooks with a stage number and a short kebab-case description, for example `1.0-data-transform.ipynb`, `1.1-data-explorer.ipynb`, and `2.0-baseline-analysis.ipynb`.
- Keep generated datasets under `data/sensDoc` and model run artifacts under `outputs`.
- After creating or changing notebook plots, execute the notebook with outputs saved and visually inspect the rendered figures. Make plots readable and visually clear, use concise labels and legends, and explain shorthand or other details in a print statement or caption below the figure.
- Keep versioned task specifications in `scratchpad/plans/` and ongoing observations, decisions, checks and handoffs in `scratchpad/notes/`. Read the relevant notes when resuming. Current user instructions and approved specifications govern scope.

## Repository organisation

- Numbered research scripts contain the substantive implementation of their corresponding research stage. Reusable packages provide genuinely shared operations. Matching shell scripts explicitly orchestrate experiment execution, GPU allocation, process lifecycle and experiment combinations. Avoid thin wrappers that delegate an entire research stage or scheduling pipeline to hidden supporting modules.
- Keep stage analyses in numbered 2.x scripts and notebooks with commented sections. Use argparse subcommands and options for reproducible verification, analysis, policy fitting, benchmarking and export. Put genuinely shared operations in `scripts/sensdoc/`.
- Keep substantive model, head, loss and worker code in the numbered trainer. Use the same Bash queue and worker operations for fixed splits, OOF encoders and training-derived smoke fixtures. Keep separate manifests for historical, fixed extension and OOF roles.
- Smoke tests must exercise the actual production execution path, using reduced fixtures and isolated outputs. Separate smoke-only orchestration is insufficient evidence of production readiness.
- Store generated data and adjudication under the relevant data audit directory. Store experiment manifests and results under the corresponding output directory. Track small reviewed inputs when a reproducible experiment needs them.
- Match the numbering and stem of Slurm launchers to the stages they orchestrate. Use an existing allocation, explicit GPU indices, job IDs, per-run logs and dry-run support. Keep the queue to one worker per selected GPU and preserve completed artifacts when resuming.
- Match analysis notebooks to experimental stages where practical. Prefer simple, explicit implementations and use the number of files that serves the research workflow.
- Use `scripts/2.1-training-encoders.py` for encoder experiments and manifest and checkpoint operations. Run the GPU queue and training-derived fixtures with `slurm/2.1-training-encoders.sh`. Keep regression checks in `tests/test_baseline.py` and use `scripts/2.0-scoring.py` for verified results and publication summaries.
- Keep approved small research inputs in version control. Freeze duplicate-family and split manifests before training, keep per-seed result identities, and base configuration choices on validation.

## Figures and publication

- Export each selected figure from its notebook plotting cell as `notebooks/figures/<notebook-stem>/<notebook-stem>-<descriptive-name>.png` using `sensdoc.publication.save_figure`. Keep the embedded output. Use a white background, 190 DPI, existing colours and readable legends. Execute affected notebooks from fresh kernels and visually inspect the PNGs.
- Use the shared colourblind-accessible encoder palette and context markers in `sensdoc.publication`. Put an unobstructed legend inside each subplot that needs one or use one complete common legend beneath the grid. Distinguish context and aggregation with markers, line styles or separate panels. Match axes for directly comparable panels and explain uncertainty intervals, metric units and sample sizes in captions.
- Use relative README image paths and exact Git allowlist entries for the published PNGs. Generate production figures only when verified results exist. After executing notebook 2.0, use `python scripts/2.0-scoring.py --export-summary --update-readme` to refresh aggregate JSON and the marked README section.
- Publish compact numeric summaries and approved metadata. Keep raw and text-bearing datasets local until redistribution and content review are complete. Preserve credentials, checkpoints, predictions, runtime manifests and detailed logs outside Git. Review both existing tracked files and new candidates before staging. Private repository visibility does not replace licence and content review.
