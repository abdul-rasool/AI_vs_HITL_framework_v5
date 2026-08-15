# Figure 4 regeneration

Figure 4 is regenerated from the final feature matrices rather than from an
untracked notebook or a copied image.

From the repository root, run:

```text
python pipeline/figure4_extract.py
python pipeline/figure4_visualize.py
```

The extraction step writes auditable CSV and JSON files to
`results/figure4/`. Panel (a) sums positive AI FEFE probabilities and weighted
pure-human FEFE labels, including the NPF category. Panel (b) counts all
positive AI class scores by confidence bin and calculates the replacement rate
from row-by-row differences between the original AI matrices and the stored
threshold-specific humanized matrices. A frame is counted as replaced only
when its original maximum AI score is below the threshold and the final row is
one-hot with a different dominant class. The extraction also reports all row
changes separately, because retained high-confidence AI rows are normalized by
the humanizer and therefore are not human replacements.

The visualization step writes `figure4.png`, `figure4.pdf`, and `figure4.svg`,
plus separate `figure4a_distribution.*` and `figure4b_intervention.*` files.
