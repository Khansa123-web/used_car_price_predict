import os
import json
import joblib

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

from data_preprocessing import (
    prepare_data,
    build_preprocessor
)


# 1. Load preprocessed data
X_train, X_test, y_train, y_test = prepare_data()

print("Training data loaded successfully!")


# 2. Build preprocessing pipeline
preprocessor = build_preprocessor(X_train)


# 3. Create complete ML pipeline
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(random_state=42))
])


# 4. Define hyperparameters for GridSearchCV
param_grid = {
    "regressor__max_depth": [5, 10, 15, None],
    "regressor__min_samples_split": [2, 5, 10]
}


# 5. Apply 5-fold cross-validation
grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)


# 6. Train and find the best model
print("\nStarting model training...")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_


# 7. Create a baseline model for comparison
baseline_model = DummyRegressor(strategy="median")

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)


# 8. Display training results
print("\nTraining completed successfully!")

print("Best Parameters:", grid_search.best_params_)

print(
    "Best Cross Validation MAE:",
    -grid_search.best_score_
)

print("Baseline MAE:", baseline_mae)


# 9. Save the best trained model
joblib.dump(best_model, "best_model.pkl")

print("\nBest model saved as best_model.pkl")


# 10. Save training summary
os.makedirs("reports", exist_ok=True)

summary = {
    "best_parameters": grid_search.best_params_,
    "best_cv_mae": float(-grid_search.best_score_),
    "baseline_mae": float(baseline_mae),
    "cross_validation_folds": 5
}

with open("reports/training_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("Training summary saved successfully!")