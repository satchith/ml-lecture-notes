"""Chapter 1: regression, classification and grouping, with the cars and the penguins."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Regression: fuel economy of cars against their weight, with the best straight line
cars = pd.read_csv("data/cars.csv")
slope, intercept = np.polyfit(cars["weight_kg"], cars["km_per_litre"], 1)
print(f"best line: km/L = {intercept:.1f} {slope * 1000:+.1f} x weight in tonnes")

# 2. Classification: bill length and depth of penguins, labelled by species
peng = pd.read_csv("data/penguins.csv").dropna(subset=["bill_length_mm", "bill_depth_mm"])
bills = peng[["bill_length_mm", "bill_depth_mm"]]

# 3. Grouping without labels: k-means is given the bills only and asked for three groups
scaled = (bills - bills.mean()) / bills.std()          # put both measurements on the same scale
groups = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(scaled)
table = pd.crosstab(peng["species"], groups)
print(table)
print(f"{table.max(axis=1).sum()} of {len(peng)} birds share a group with most of their species")

# 4. Three panels
fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
ax[0].scatter(cars["weight_kg"], cars["km_per_litre"], s=8, color="0.5")
w = np.array([700, 2400])
ax[0].plot(w, intercept + slope * w, color="k", lw=1.5)
ax[0].set(xlabel="weight (kg)", ylabel="fuel economy (km/L)", title="(a) regression")
for name, marker in zip(["Adelie", "Chinstrap", "Gentoo"], "os^"):
    rows = peng["species"] == name
    ax[1].scatter(bills.loc[rows, "bill_length_mm"], bills.loc[rows, "bill_depth_mm"],
                  s=12, marker=marker, label=name)
ax[1].legend(frameon=False, fontsize=8)
ax[1].set(xlabel="bill length (mm)", ylabel="bill depth (mm)", title="(b) classification")
for k, marker in enumerate("DPX"):
    rows = groups == k
    ax[2].scatter(bills.loc[rows, "bill_length_mm"], bills.loc[rows, "bill_depth_mm"],
                  s=12, marker=marker, color=f"C{k + 3}")
ax[2].set(xlabel="bill length (mm)", ylabel="bill depth (mm)", title="(c) grouping without labels")
fig.tight_layout()
fig.savefig("figures/ch01_learning_types.pdf")
