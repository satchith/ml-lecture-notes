"""Chapter 2 example: describing and preparing the Palmer penguins data."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", None)
numeric = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

# 1. Load the table and look at the first rows
df = pd.read_csv("data/penguins.csv")
print(df.shape)
print(df.head(4))

# 2. Missing values and class balance
print("missing:", df.isna().sum().to_dict())
print("birds per species:", df["species"].value_counts().to_dict())

# 3. Mean and standard deviation of each measurement, and the mean of each species
print(df[numeric].agg(["mean", "std"]).round(1))
print(df.groupby("species")[numeric].mean().round(1))

# 4. Correlation of bill length and depth: all birds, then each species (Simpson's paradox)
print("r, all birds:", round(df["bill_length_mm"].corr(df["bill_depth_mm"]), 2))
for name, group in df.groupby("species"):
    print(f"r, {name}:", round(group["bill_length_mm"].corr(group["bill_depth_mm"]), 2))

# 5. Figure 2.1 of the main text: bill sizes and body mass, coloured by species
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for name, group in df.groupby("species"):
    axes[0].scatter(group["bill_length_mm"], group["bill_depth_mm"], s=14, alpha=0.8, label=name)
    axes[1].hist(group["body_mass_g"].dropna(), bins=15, alpha=0.6, label=name)
axes[0].set(xlabel="bill length (mm)", ylabel="bill depth (mm)")
axes[1].set(xlabel="body mass (g)", ylabel="number of birds")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig("figures/ch02_penguins.pdf")

# 6. Preparation: remove missing rows, one-hot encode the island, split, standardise
df = df.dropna(subset=numeric)
X = pd.get_dummies(df[numeric + ["island"]], columns=["island"], dtype=float)
y = df["species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=0)
mean, std = X_train[numeric].mean(), X_train[numeric].std()   # training set only
X_train[numeric] = (X_train[numeric] - mean) / std
X_test[numeric] = (X_test[numeric] - mean) / std
print("training and test birds:", len(X_train), len(X_test))
print("measurements:", list(X_train.columns[:4]))
print("island columns:", list(X_train.columns[4:]))
print("test-set means after scaling:", X_test[numeric].mean().round(2).to_list())
