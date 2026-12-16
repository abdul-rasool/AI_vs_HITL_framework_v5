# AI vs human-in-the-loop (HITL) Framework

This repository contains the code, feature files, figures, and analysis outputs for the human-in-the-loop (HITL) autism-classification study. It compares AI-only, humanized-AI, pure-human, and multimodal FEFE+EG configurations.

## Repository status

This repository is intended for restricted internal review and reruns by authorized study personnel. Keep the GitHub repository private. Raw participant frames, participant-linked metadata, and raw crowdsourcing exports are excluded and retained only in approved restricted storage.

The study data are governed by the applicable consent and institutional review procedures, including Stanford IRB protocol 39562. GitHub access should be limited to people authorized by the study team.

## Contents

- `src/`: feature extraction, HITL replacement, model, cross-validation, evaluation, and utility code.
- `pipeline/`: scripts that build feature sets, run experiments, perform threshold and statistical analyses, and generate paper figures.
- `data/`: not included in this release; authorized users must supply restricted inputs separately.
- `features/`: AI, humanized-AI, pure-human, and combined feature matrices.
- `results/`: threshold sweeps, statistical summaries, figures, tables, and manifests.
- `run.sh`: staged end-to-end reproduction script.

## Reproduction

Use an isolated environment with the dependencies listed in `requirements.txt` (see `ENVIRONMENT.md`). From the repository root on Linux or macOS:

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



The pipeline expects separately authorized access to restricted source inputs in the expected data/ layout. The committed feature matrices and saved results are frozen reference artifacts generated during an earlier authorized analysis workflow. The current extraction implementation contains revised gaze and facial-output handling and is not asserted to reproduce those reference matrices exactly. Differences in extraction code, dependency versions, model assets, and landmark detection can produce different features. A fresh extraction would require repeating HITL humanization and all downstream analyses and would constitute a new analysis. The archived reference matrices were therefore retained as the authoritative inputs for the reported results.



## Gaze coding and saved-output validation

The active gaze extractor encodes Eye Contact as 1 when the average gaze angle is below 8 degrees and No Eye Contact as 0 when it is 8 degrees or greater. It returns NaN when Face Mesh detects no facial landmarks or when a frame cannot be read.

The committed AI gaze matrices contain 1,000 valid binary values: 758 Eye Contact values and 242 No Eye Contact values, with no NaN values. The committed humanized gaze matrices contain 687 Eye Contact values and 313 No Eye Contact values, also with no NaN values. Humanization changed 483 values: 206 from No Eye Contact to Eye Contact and 277 from Eye Contact to No Eye Contact. The NaN behavior is an implemented fallback in the extractor, not an observed value in the committed analyzed gaze matrices. These counts describe the frozen reference matrices used for the manuscript and do not assert that future extractions using the current code will reproduce them exactly.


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

Generated audit tables and figure files are written under `results/`. Figure-number mappings are recorded in `results/results_manifest.csv`; the manifest includes Figures 3, 4, 8, 9, 10 and S5 as well as fold-level outputs. When a supplementary item has two files (S3/S4), `figure_file` contains both repository-relative paths separated by a semicolon.

## Citation and contact

A related paper (https://ai.jmir.org/2026/1/e84699/) is published in JMIR AI (6.1 impact factor). 

Rasool A, Dunlap K, Husic A, Kline A, Azizian P, Wall DP, Washington P, Balancing Human and AI Features for Digital Autism Diagnostics from Home Videos: Human-In-The-Loop Machine Learning Study.
JMIR AI 2026;5:e84699, doi: 10.2196/84699, PMID: 43063479, PMCID: 13839266. 
