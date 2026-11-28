"""Chapter 1: learning versus memorising, with ten cars."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. All cars with a known engine power; ten of them, evenly spread in power, are the training cars
cars = pd.read_csv("data/cars.csv").dropna(subset=["power_hp"])
cars = cars.sort_values("power_hp").reset_index(drop=True)
chosen = np.linspace(0, len(cars) - 1, 10).round().astype(int)
train, others = cars.loc[chosen], cars.drop(chosen)
x = lambda table: table["power_hp"].to_numpy() / 100        # power in units of 100 hp
y = lambda table: table["km_per_litre"].to_numpy()

# 2. Fit curves of increasing flexibility (polynomials of degree 0 to 9) to the ten cars
def typical_miss(w, table):
    return np.sqrt(np.mean((np.polyval(w, x(table)) - y(table)) ** 2))

errors, curves = [], {}
for degree in range(10):
    w = np.polyfit(x(train), y(train), degree)
    errors.append((degree, typical_miss(w, train), typical_miss(w, others)))
    curves[degree] = w
    print(f"degree {degree}: typical miss on the 10 cars {errors[-1][1]:.2f} km/L, "
          f"on the other {len(others)} cars {errors[-1][2]:.2f} km/L")
errors = np.array(errors)

# 3. Figure: the curves, and the two errors against flexibility
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax[0].scatter(x(others) * 100, y(others), s=6, color="0.8", label="other cars")
grid = np.linspace(0.45, 2.3, 400)
for degree, colour in ((1, "tab:blue"), (2, "tab:green"), (9, "tab:red")):
    ax[0].plot(grid * 100, np.clip(np.polyval(curves[degree], grid), -5, 30), color=colour,
               label=f"degree {degree}")
ax[0].scatter(x(train) * 100, y(train), s=25, color="k", zorder=3, label="the ten cars")
ax[0].set(ylim=(0, 22), xlabel="engine power (hp)", ylabel="fuel economy (km/L)", title="(a)")
ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
shown = np.maximum(errors[:, 1], 0.1)                   # an error of 0 cannot be drawn on a log axis
ax[1].plot(errors[:, 0], shown, "o-", label="on the ten cars")
ax[1].annotate("zero: passes through\nevery training car", (9, 0.1), xytext=(2.5, 0.12), fontsize=8,
               arrowprops=dict(arrowstyle="->", lw=0.8))
ax[1].plot(errors[:, 0], errors[:, 2], "s-", label="on the other cars")
ax[1].set(yscale="log", ylim=(0.08, 3e4), xlabel="degree of the curve (flexibility)", ylabel="typical miss (km/L)",
          title="(b)", xticks=range(10))
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("figures/ch01_overfitting.pdf")
