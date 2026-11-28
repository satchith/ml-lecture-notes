"""Chapter 4: how much a fitted curve changes when the training cars change."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. All cars; twenty different training sets of fifteen cars each, drawn at random
cars = pd.read_csv("data/cars.csv")
weight_t, km_l = cars["weight_kg"].to_numpy() / 1000, cars["km_per_litre"].to_numpy()
rng = np.random.default_rng(0)
samples = [rng.choice(len(cars), 15, replace=False) for _ in range(20)]
grid = np.linspace(0.75, 2.3, 200)

# 2. Fit a straight line and a flexible curve (degree 6) to every training set
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for a, degree, name in zip(ax, (1, 6), ("(a) straight line: rigid", "(b) degree 6: flexible")):
    a.scatter(weight_t * 1000, km_l, s=5, color="0.85")
    spread = []
    for idx in samples:
        w = np.polyfit(weight_t[idx], km_l[idx], degree)
        curve = np.polyval(w, grid)
        spread.append(curve)
        a.plot(grid * 1000, np.clip(curve, -5, 30), color="tab:blue", lw=0.8, alpha=0.7)
    spread = np.array(spread)
    print(f"degree {degree}: average spread of the 20 curves {spread.std(axis=0).mean():.2f} km/L")
    a.set(ylim=(0, 22), xlabel="weight (kg)", title=name)
ax[0].set(ylabel="fuel economy (km/L)")
fig.tight_layout()
fig.savefig("figures/ch04_variance.pdf")
