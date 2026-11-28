"""Chapter 4: a penalty on large parameters (ridge regression) for the ten cars of Chapter 1."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge

# 1. The same ten training cars as in Chapter 1, and the other 382
cars = pd.read_csv("data/cars.csv").dropna(subset=["power_hp"])
cars = cars.sort_values("power_hp").reset_index(drop=True)
chosen = np.linspace(0, len(cars) - 1, 10).round().astype(int)
ten, others = cars.loc[chosen], cars.drop(chosen)
x = lambda table: table[["power_hp"]].to_numpy() / 100

# 2. A degree-9 curve with no penalty, a small penalty and a large penalty
def curve(alpha):
    last = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
    return make_pipeline(PolynomialFeatures(9, include_bias=False), StandardScaler(), last)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.scatter(others["power_hp"], others["km_per_litre"], s=6, color="0.85", label="other cars")
grid = np.linspace(0.46, 2.3, 300)[:, None]
for alpha, colour in ((0, "tab:red"), (0.001, "tab:green"), (10, "tab:blue")):
    model = curve(alpha).fit(x(ten), ten["km_per_litre"])
    miss = lambda t: np.sqrt(np.mean((model.predict(x(t)) - t["km_per_litre"]) ** 2))
    print(f"penalty {alpha:g}: error on the ten cars {miss(ten):.2f} km/L, "
          f"on the other cars {miss(others):.2f} km/L, "
          f"largest parameter {np.abs(model[-1].coef_).max():.3g}")
    ax.plot(grid * 100, np.clip(model.predict(grid), -5, 30), color=colour,
            label=f"penalty {alpha:g}")
ax.scatter(ten["power_hp"], ten["km_per_litre"], s=25, color="k", zorder=3, label="the ten cars")
ax.set(ylim=(0, 22), xlabel="engine power (hp)", ylabel="fuel economy (km/L)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/ch04_penalty.pdf")
