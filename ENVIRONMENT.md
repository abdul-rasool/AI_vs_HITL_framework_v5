# Environment and rerun record

The repository does not contain participant videos, sampled frames, participant-linked labels, or raw worker exports. Those inputs remain in approved restricted storage and are required for feature extraction. The tracked feature matrices and figures are preserved derived outputs; changing the extraction code does not regenerate those historical outputs.

Create an isolated environment and install the broad dependency set with:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip freeze > Test/environment.freeze.txt
```

Before reporting a new rerun, record the Python version, package freeze, model
files/checksums, input manifest, and output directory. Do not commit the freeze
file if it contains private package indexes or credentials.
