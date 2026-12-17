import joblib

files = [
    "models/logistic_regression.pkl",
    "models/random_forest.pkl",
    "data/processed/uci_processed_data.pkl"
]

for file in files:
    print("\n" + "=" * 50)
    print("FILE:", file)

    obj = joblib.load(file)

    print("TYPE:", type(obj))

    if isinstance(obj, dict):
        print("KEYS:", list(obj.keys()))

        for key, value in obj.items():
            if hasattr(value, "shape"):
                print(key, "SHAPE:", value.shape)
            else:
                print(key, "TYPE:", type(value))

    elif hasattr(obj, "n_features_in_"):
        print("INPUT FEATURES:", obj.n_features_in_)

    elif hasattr(obj, "named_steps"):
        print("PIPELINE STEPS:", list(obj.named_steps.keys()))

print("\nModel inspection completed!")