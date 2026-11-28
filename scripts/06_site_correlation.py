
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "Projects" / "UnderwaterVesselProject"
DATA = ROOT / "outputs" / "eda"
OUT = DATA / "plots"

bands = sorted(
    [c for c in pd.read_csv(DATA / "eda_sample.csv", nrows=1).columns
     if c.startswith("TOL_")],
    key=lambda x: float(x.replace("TOL_", ""))
)

df = pd.read_csv(DATA / "eda_sample.csv")

pooled = df[bands].corr().to_numpy()

site_matrices = [
    df.loc[df.site == site, bands].corr().to_numpy()
    for site in sorted(df.site.unique())
]

within = np.mean(site_matrices, axis=0)

frequencies = np.array([
    float(b.replace("TOL_", "")) for b in bands
])

def correlation_decay(matrix, name):
    results = []

    for separation in range(1, len(bands)):
        values = [
            matrix[i, i + separation]
            for i in range(len(bands) - separation)
        ]

        results.append({
            "matrix": name,
            "band_separation": separation,
            "mean_correlation": np.mean(values),
            "std_correlation": np.std(values),
            "pairs": len(values),
        })

    return results

results = (
    correlation_decay(pooled, "pooled")
    + correlation_decay(within, "within_site")
)

decay = pd.DataFrame(results)
decay.to_csv(OUT / "frequency_correlation_decay.csv", index=False)

# Adjacent frequency correlation by site
adjacent = []

for site, matrix in zip(sorted(df.site.unique()), site_matrices):
    values = np.diag(matrix, k=1)

    adjacent.append({
        "site": site,
        "mean_adjacent_correlation": float(np.mean(values)),
        "min_adjacent_correlation": float(np.min(values)),
        "max_adjacent_correlation": float(np.max(values)),
    })

pd.DataFrame(adjacent).to_csv(
    OUT / "site_adjacent_correlations.csv",
    index=False
)

print("\n=== CORRELATION DECAY ===")
print(
    decay[decay.band_separation.isin([1, 2, 3, 5, 10, 15, 20])]
    .to_string(index=False)
)

print("\n=== ADJACENT CORRELATION BY SITE ===")
print(pd.DataFrame(adjacent).to_string(index=False))
