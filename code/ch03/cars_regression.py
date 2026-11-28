"""Chapter 3 example: fuel economy of cars by least squares and by gradient descent."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 1. Load the cars, drop the six without a power value, and keep a quarter for testing
cars = pd.read_csv("data/cars.csv").dropna(subset=["power_hp"])
cars["weight_t"] = cars["weight_kg"] / 1000              # weight in tonnes
train, test = train_test_split(cars, test_size=0.25, random_state=0)
y_train, y_test = train["km_per_litre"].to_numpy(), test["km_per_litre"].to_numpy()

def with_ones(frame, features):
    """Feature columns with a first column of ones, which multiplies the intercept w0."""
    return np.column_stack([np.ones(len(frame)), frame[features].to_numpy()])

def report(name, pred):
    rmse = np.sqrt(np.mean((pred - y_test) ** 2))
    r2 = 1 - np.sum((pred - y_test) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
    print(f"{name}: test RMSE {rmse:.2f} km/L, R^2 {r2:.2f}")

# 2. Baseline: always predict the mean of the training cars
report("baseline (always 9.9 km/L)", np.full(len(test), y_train.mean()))

# 3. Least squares with weight, then with weight and power
for features in (["weight_t"], ["weight_t", "power_hp"]):
    w = np.linalg.lstsq(with_ones(train, features), y_train, rcond=None)[0]
    print("parameters:", np.round(w, 3))
    pred = with_ones(test, features) @ w
    report(" + ".join(features), pred)
    if features == ["weight_t"]:
        w_line = w                                       # kept for the figure

# 4. Figure 3.3 of the main text: the line, and predicted against actual for the test cars
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].scatter(train["weight_kg"], y_train, s=10, color="0.45")
t = np.array([0.7, 2.4])
ax[0].plot(t * 1000, w_line[0] + w_line[1] * t, color="k", lw=1.5)
ax[0].set(xlabel="weight (kg)", ylabel="fuel economy (km/L)", title="(a)")
ax[1].scatter(y_test, pred, s=12, color="0.45")
ax[1].plot([3, 20], [3, 20], color="k", lw=1)
ax[1].set(xlabel="actual fuel economy (km/L)", ylabel="predicted (km/L)", title="(b)")
fig.tight_layout()
fig.savefig("figures/ch03_cars_fit.pdf")

# 5. Gradient descent for the same two-feature model, standardised and in raw units
def descend(X, eta, steps):
    w = np.zeros(X.shape[1])                              # start with every parameter at zero
    for _ in range(steps):
        w = w - eta * 2 / len(y_train) * X.T @ (X @ w - y_train)
    return np.mean((X @ w - y_train) ** 2)                # loss after the last step

raw = train[["weight_kg", "power_hp"]]
standardised = with_ones((raw - raw.mean()) / raw.std(), ["weight_kg", "power_hp"])
in_kg_and_hp = with_ones(raw, ["weight_kg", "power_hp"])
for name, X, eta in (("standardised", standardised, 0.3), ("kg and hp", in_kg_and_hp, 2.9e-7)):
    print(f"{name}, step size {eta:g}: loss after 50 steps {descend(X, eta, 50):.2f}, "
          f"after 100000 steps {descend(X, eta, 100000):.2f}")
