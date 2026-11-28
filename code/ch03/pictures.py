"""Chapter 3: pictures of least squares and of gradient descent, using the cars."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

cars = pd.read_csv("data/cars.csv").dropna(subset=["power_hp"])
train, _ = train_test_split(cars, test_size=0.25, random_state=0)
weight_t = train["weight_kg"].to_numpy() / 1000
km_l = train["km_per_litre"].to_numpy()

# 1. Least squares on twelve cars: the misses (residuals), and the loss as a bowl
few = train.sample(12, random_state=1)
x, y = few["weight_kg"].to_numpy() / 1000, few["km_per_litre"].to_numpy()
slope, intercept = np.polyfit(x, y, 1)
fig = plt.figure(figsize=(10, 3.8))
ax = fig.add_subplot(1, 2, 1)
for xi, yi in zip(x, y):
    ax.plot([xi * 1000] * 2, [yi, intercept + slope * xi], color="tab:red", lw=2)
ax.scatter(x * 1000, y, color="k", s=18, zorder=3)
t = np.array([x.min() - 0.1, x.max() + 0.1])
ax.plot(t * 1000, intercept + slope * t, color="tab:blue", lw=1.5)
ax.set(xlabel="weight (kg)", ylabel="fuel economy (km/L)", title="(a) the misses")
z = (x - x.mean()) / x.std()                         # standardised weight: the bowl is round
a, b = y.mean(), np.polyfit(z, y, 1)[0]
A, B = np.meshgrid(np.linspace(a - 6, a + 6, 60), np.linspace(b - 6, b + 6, 60))
L = np.mean((A[..., None] + B[..., None] * z - y) ** 2, axis=-1)
ax = fig.add_subplot(1, 2, 2, projection="3d")
ax.plot_surface(A, B, L, cmap="viridis", alpha=0.85, linewidth=0)
ax.scatter([a], [b], [np.mean((a + b * z - y) ** 2)], color="tab:red", s=30)
ax.set(xlabel="intercept knob", ylabel="slope knob", title="(b) loss for every setting of the knobs")
ax.view_init(elev=28, azim=-60)
fig.tight_layout()
fig.savefig("figures/ch03_least_squares.pdf")

# 2. Gradient descent: steps on a simple curve, then on the cars with two choices of units
def descend(X, y, w, eta, steps):
    path = [w.copy()]
    for _ in range(steps):
        w = w - eta * 2 / len(y) * X.T @ (X @ w - y)  # step downhill
        path.append(w.copy())
    return np.array(path)

fig, axs = plt.subplots(2, 2, figsize=(9, 7.2))
loss = lambda w: (w - 2.0) ** 2
ws = np.linspace(-1.5, 5.5, 200)
for ax, eta, title in [(axs[0, 0], 0.15, "(a) sensible step size"),
                       (axs[0, 1], 1.05, "(b) step size too large")]:
    ax.plot(ws, loss(ws), color="0.6")
    w, pts = -0.5, [-0.5]
    for _ in range(8):
        w = w - eta * 2 * (w - 2.0)                    # the slope of (w - 2)^2 is 2(w - 2)
        pts.append(w)
    pts = np.array(pts)
    ax.plot(pts, loss(pts), "o-", color="tab:red", ms=4, lw=1)
    ax.annotate("start", (pts[0], loss(pts[0])), textcoords="offset points", xytext=(8, -2))
    ax.set(xlim=(-1.5, 5.5), ylim=(-0.5, 12), xlabel="knob $w$", ylabel="loss", title=title)

for ax, standardise, title in [(axs[1, 0], True, "(c) weight standardised: round bowl"),
                               (axs[1, 1], False, "(d) weight in tonnes: long valley")]:
    u = (weight_t - weight_t.mean()) / weight_t.std() if standardise else weight_t
    X = np.column_stack([np.ones(len(u)), u])
    best = np.linalg.lstsq(X, km_l, rcond=None)[0]
    # largest step size that does not blow up, found by halving until the loss stops growing
    eta = 2.0
    with np.errstate(all="ignore"):
        while not np.mean((X @ descend(X, km_l, best + 1, eta, 50)[-1] - km_l) ** 2) < 1e3:
            eta /= 2
    eta *= 0.6                                       # a comfortable 60% of that limit
    path = descend(X, km_l, best + np.array([-5.0, 4.0]), eta, 40)
    W0, W1 = np.meshgrid(np.linspace(best[0] - 8, best[0] + 8, 200),
                         np.linspace(best[1] - 8, best[1] + 8, 200))
    L = np.mean((W0[..., None] + W1[..., None] * u - km_l) ** 2, axis=-1)
    ax.contour(W0, W1, L, levels=np.geomspace(L.min() * 1.05, L.max(), 12), colors="0.6", linewidths=0.7)
    ax.plot(path[:, 0], path[:, 1], "o-", color="tab:red", ms=3, lw=1)
    ax.plot(*best, "k*", ms=10)
    ax.set_aspect("equal")
    ax.set(xlabel="intercept knob", ylabel="slope knob", title=title)
    print(f"{title}: step size {eta:.3f}, distance from the best knobs after 40 steps "
          f"{np.linalg.norm(path[-1] - best):.2f}")
fig.tight_layout()
fig.savefig("figures/ch03_gd_pictures.pdf")
