# AI vs HITL Framework

This repository contains the code, feature files, figures, and analysis outputs for the human-in-the-loop (HITL) autism-classification study. It compares AI-only, humanized-AI, pure-human, and multimodal FEFE+EG configurations.

## Repository status

This repository is intended for restricted internal review and reruns by authorized study personnel. Keep the GitHub repository private. Raw participant frames, participant-linked metadata, and raw crowdsourcing exports are excluded and retained only in approved restricted storage.

The study data are governed by the applicable consent and institutional review procedures, including Stanford IRB protocol 39562. GitHub access should be limited to people authorized by the study team.

## Contents

- `src/`: feature extraction, HITL replacement, model, cross-validation, evaluation, and utility code.
- `pipeline/`: scripts that build feature sets, run experiments, perform threshold and statistical analyses, and generate paper figures.
- `data/`: sampled frames, participant metadata/labels, and human-annotation exports.
- `features/`: AI, humanized-AI, pure-human, and combined feature matrices.
- `results/`: threshold sweeps, statistical summaries, figures, tables, and manifests.
- `run.ipynb`: notebook-based workflow for interactive inspection.
- `run.sh`: staged end-to-end reproduction script.

## Reproduction

Use the established project Python environment with the dependencies required by the scripts. From the repository root on Linux or macOS:

```bash
./run.sh
```

On Windows, run the six pipeline scripts with the project Python environment, or use WSL/Git Bash to run `run.sh`.

The stages are:

1. Build feature sets.
2. Run five-fold cross-validation experiments.
3. Run the facial confidence-threshold sweep.
4. Compute statistical analyses and confidence intervals.
5. Generate paper figures.
6. Generate the results manifest.

To start at a later stage or write outputs to another directory:

```bash
./run.sh 3
./run.sh --output rerun
```

The pipeline expects the project data and feature directories to be available. A full rerun requires separately authorized access to the excluded data, placed in the expected `data/` layout. A rerun can overwrite or regenerate files under `features/` and `results/`; preserve the current final outputs before experimenting with alternate settings.

## Main analysis conventions

- FEFE uses seven facial-emotion classes.
- EG is the binary gaze feature derived from eye-corner geometry.
- Facial HITL decisions use the maximum FEFE class probability as confidence.
- Threshold-dependent facial analyses evaluate thresholds from 0.1 through 0.9.
- Model evaluation uses five-fold cross-validation at the video level.
- Aggregate out-of-fold metrics concatenate one held-out prediction per video across the five folds.

## Data protection

The following material is retained outside this repository in approved restricted storage:

- `data/frames/`: participant still frames.
- `data/crowdsource annotations/`: participant-linked labels and raw worker annotation exports.

These paths must never be committed to this repository.

Do not commit credentials, API keys, `.env` files, or service-account files. The repository `.gitignore` excludes common environment and secret-file names, but review `git status` before every push.

## Figures and auditability

Figure-generation scripts are in `pipeline/`. In particular, Figure 4 can be regenerated with:

```bash
python pipeline/figure4_extract.py
python pipeline/figure4_visualize.py
```

Generated audit tables and figure files are written under `results/`.

## Citation and contact

Use the associated manuscript and supplementary materials for the study description, reported metrics, ethical details, and citation information. For access, data-governance, or rerun questions, contact the study PI.
