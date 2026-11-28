
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.home() / "Projects" / "UnderwaterVesselProject"
DATA = ROOT / "outputs" / "eda"
OUT = DATA / "plots"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "eda_sample.csv")

bands = sorted(
    [c for c in df.columns if c.startswith("TOL_")],
    key=lambda x: float(x.replace("TOL_", ""))
)

sites = sorted(df["site"].unique())

# ---------------------------------------------------------
# 1. Station spectral profiles
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(14, 7))

for site in sites:
    subset = df[df["site"] == site][bands]

    medians = subset.median()
    q25 = subset.quantile(0.25)
    q75 = subset.quantile(0.75)

    x = np.arange(len(bands))

    ax.plot(x, medians, marker="o", label=site)
    ax.fill_between(x, q25, q75, alpha=0.08)

ax.set_xticks(np.arange(len(bands)))
ax.set_xticklabels(
    [b.replace("TOL_", "") for b in bands],
    rotation=75
)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Recorded acoustic level")
ax.set_title("Spectral Profile by Monitoring Site")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(OUT / "01_site_spectral_profiles.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 2. Frequency distribution histograms
# ---------------------------------------------------------

fig, axes = plt.subplots(5, 5, figsize=(18, 15))

for i, band in enumerate(bands):
    ax = axes.flat[i]
    values = df[band].dropna()

    ax.hist(values, bins=45)
    ax.set_title(band.replace("TOL_", "") + " Hz")
    ax.set_xlabel("Level")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.2)

fig.suptitle("Acoustic Level Distributions by Frequency", y=1.01)
fig.tight_layout()
fig.savefig(OUT / "02_frequency_distributions.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 3. Site x frequency median heatmap
# ---------------------------------------------------------

median_matrix = (
    df.groupby("site")[bands]
    .median()
    .reindex(sites)
    .to_numpy()
)

fig, ax = plt.subplots(figsize=(17, 7))

im = ax.imshow(median_matrix, aspect="auto")

ax.set_yticks(np.arange(len(sites)))
ax.set_yticklabels(sites)
ax.set_xticks(np.arange(len(bands)))
ax.set_xticklabels(
    [b.replace("TOL_", "") for b in bands],
    rotation=75
)

ax.set_title("Median Acoustic Level: Site × Frequency")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Monitoring Site")

fig.colorbar(im, ax=ax, label="Median recorded level")
fig.tight_layout()
fig.savefig(OUT / "03_site_frequency_heatmap.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 4. Pooled frequency correlation
# ---------------------------------------------------------

pooled_corr = df[bands].corr()

fig, ax = plt.subplots(figsize=(12, 10))

im = ax.imshow(pooled_corr, vmin=-1, vmax=1)

ax.set_xticks(np.arange(len(bands)))
ax.set_yticks(np.arange(len(bands)))

labels = [b.replace("TOL_", "") for b in bands]

ax.set_xticklabels(labels, rotation=90)
ax.set_yticklabels(labels)

ax.set_title("Pooled Frequency Correlation")

fig.colorbar(im, ax=ax, label="Pearson correlation")
fig.tight_layout()
fig.savefig(OUT / "04_pooled_frequency_correlation.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 5. Average within-site frequency correlation
# ---------------------------------------------------------

correlations = []

for site in sites:
    subset = df.loc[df["site"] == site, bands]

    if len(subset) >= 100:
        correlations.append(subset.corr().to_numpy())

within_site_corr = np.mean(correlations, axis=0)

fig, ax = plt.subplots(figsize=(12, 10))

im = ax.imshow(within_site_corr, vmin=-1, vmax=1)

ax.set_xticks(np.arange(len(bands)))
ax.set_yticks(np.arange(len(bands)))
ax.set_xticklabels(labels, rotation=90)
ax.set_yticklabels(labels)

ax.set_title("Mean Within-Site Frequency Correlation")

fig.colorbar(im, ax=ax, label="Mean Pearson correlation")
fig.tight_layout()
fig.savefig(OUT / "05_within_site_frequency_correlation.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------
# 6. Export correlation matrices and summaries
# ---------------------------------------------------------

pooled_corr.to_csv(OUT / "pooled_frequency_correlation.csv")

pd.DataFrame(
    within_site_corr,
    index=bands,
    columns=bands
).to_csv(OUT / "within_site_frequency_correlation.csv")

print("VISUAL EDA COMPLETE")
print(f"Sites: {len(sites)}")
print(f"Frequency bands: {len(bands)}")
print(f"Sample observations: {len(df):,}")
print(f"Plots saved to: {OUT}")
