"""Chapter 4: choosing the flexibility of the model by five-fold cross-validation."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression

# 1. The training and test cars of Chapter 3; the test cars are not touched until the end
cars = pd.read_csv("data/cars.csv").dropna(subset=["power_hp"])
train, test = train_test_split(cars, test_size=0.25, random_state=0)

def model(degree):
    """Curved features of the given degree, standardised, then least squares."""
    return make_pipeline(PolynomialFeatures(degree, include_bias=False),
                         StandardScaler(), LinearRegression())

# 2. Five-fold cross-validation for two sets of features and several degrees
folds = KFold(n_splits=5, shuffle=True, random_state=0)
feature_sets = {"weight, power": ["weight_kg", "power_hp"],
                "weight, power, year": ["weight_kg", "power_hp", "year"]}
results = {}
for name, features in feature_sets.items():
    results[name] = []
    for degree in range(1, 5):
        errors = -cross_val_score(model(degree), train[features], train["km_per_litre"],
                                  cv=folds, scoring="neg_root_mean_squared_error")
        results[name].append(errors.mean())
        print(f"{name}, degree {degree}: fold errors {np.round(errors, 2)}, mean {errors.mean():.2f} km/L")

# 3. Refit the best choice on all training cars and test it once
best_name = min(results, key=lambda n: min(results[n]))
best_degree = int(np.argmin(results[best_name])) + 1
features = feature_sets[best_name]
final = model(best_degree).fit(train[features], train["km_per_litre"])
pred = final.predict(test[features])
print(f"chosen: {best_name}, degree {best_degree}; "
      f"test RMSE {np.sqrt(np.mean((pred - test['km_per_litre']) ** 2)):.2f} km/L")

# 4. Figure: cross-validation error against degree, and predicted against actual on the test cars
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
for (name, errs), marker in zip(results.items(), "os"):
    ax[0].plot(range(1, 5), errs, marker + "-", label=name)
ax[0].set(xlabel="degree of the curve", ylabel="validation error (km/L)",
          xticks=range(1, 5), title="(a)")
ax[0].legend(frameon=False, fontsize=8)
ax[1].scatter(test["km_per_litre"], pred, s=12, color="0.45")
ax[1].plot([3, 20], [3, 20], color="k", lw=1)
ax[1].set(xlabel="actual fuel economy (km/L)", ylabel="predicted (km/L)",
          title=f"(b) {best_name}, degree {best_degree}")
fig.tight_layout()
fig.savefig("figures/ch04_cross_validation.pdf")
