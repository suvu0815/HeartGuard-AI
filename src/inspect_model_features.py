import joblib

models = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Random Forest": "models/random_forest.pkl"
}

for name, path in models.items():
    print("\n" + "=" * 50)
    print(name)

    model = joblib.load(path)

    print("Number of features:", model.n_features_in_)

    if hasattr(model, "feature_names_in_"):
        print("Feature names:")
        for feature in model.feature_names_in_:
            print("-", feature)
    else:
        print("Feature names are not stored in this model.")

print("\nInspection completed!")