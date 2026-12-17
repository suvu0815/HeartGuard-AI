import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif

# 1. Load dataset
df = pd.read_csv(
    "data/raw/heart_attack_prediction_cleaned.csv"
)

# 2. Separate features and target
X = pd.get_dummies(
    df.drop(columns=["heart_attack_risk"]),
    drop_first=True,
    dtype=int
)

y = df["heart_attack_risk"].to_numpy()

# 3. Actual Mutual Information
real_mi = mutual_info_classif(
    X, y, random_state=42
)

observed_max = real_mi.max()

# 4. Permutation Test
rng = np.random.default_rng(42)

n_permutations = 499
null_max = []

for i in range(n_permutations):

    shuffled_y = rng.permutation(y)

    mi = mutual_info_classif(
        X,
        shuffled_y,
        random_state=42
    )

    null_max.append(mi.max())

    if (i + 1) % 100 == 0:
        print(f"Completed: {i + 1}/{n_permutations}")

# 5. Calculate p-value
null_max = np.array(null_max)

p_value = (
    1 + np.sum(null_max >= observed_max)
) / (n_permutations + 1)

# 6. Results
print("\n========== RESEARCH RESULTS ==========")

print("Observed Maximum MI:", observed_max)

print("Mean Random Maximum MI:",
      null_max.mean())

print("95th Percentile of Null MI:",
      np.percentile(null_max, 95))

print("Permutation p-value:", p_value)

if p_value < 0.05:
    print("Conclusion: Significant feature-target signal detected.")
else:
    print("Conclusion: No statistically significant signal detected.")

print("======================================")