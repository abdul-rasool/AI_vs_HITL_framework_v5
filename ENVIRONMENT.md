# Environment and repository scope

This repository excludes participant videos, sampled frames, participant-linked labels, and raw worker exports because these governed research data remain in approved restricted storage. The repository includes the final derived feature matrices and saved analysis outputs used for the manuscript. Reviewers can inspect the included code, derived features, and reported-output files, but end-to-end feature re-extraction requires separately authorized access to the restricted inputs.

In the active gaze implementation, Eye Contact is encoded as 1 when the average gaze angle is below 8 degrees, No Eye Contact as 0 when it is 8 degrees or greater, and NaN is returned when Face Mesh detects no facial landmarks or a frame cannot be read. The committed AI gaze matrices contain 1,000 valid binary values (758 ones and 242 zeros) and no NaN values. The committed humanized gaze matrices contain 1,000 valid binary values (687 ones and 313 zeros) and no NaN values. Gaze humanization changed 483 values: 206 from 0 to 1 and 277 from 1 to 0. Thus, the NaN branch is an implemented fallback that was not encountered in the committed, analyzed gaze matrices. The committed feature matrices and saved results are frozen reference artifacts generated during an earlier authorized analysis workflow. The current extraction implementation contains revised gaze and facial-output handling and is not asserted to reproduce those reference matrices exactly. Differences in extraction code, dependency versions, model assets, and landmark detection can produce different features. A fresh extraction would require repeating HITL humanization and all downstream analyses and would constitute a new analysis. The archived reference matrices were therefore retained as the authoritative inputs for the reported results.


Create an isolated environment and install the broad dependency set with:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip freeze > Test/environment.freeze.txt
```

For any future authorized rerun, record the Python version, package freeze, model files and checksums, restricted-input manifest identifier, code commit, and output directory. Do not commit participant data, credentials, private package indexes, or other restricted information.
