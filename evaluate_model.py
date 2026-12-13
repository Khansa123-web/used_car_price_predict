import os
import json
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from data_preprocessing import prepare_data


# 1. Check if trained model exists
MODEL_PATH = "best_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )


# 2. Load saved model
model = joblib.load(MODEL_PATH)

print("Saved model loaded successfully!")


# 3. Load test data
X_train, X_test, y_train, y_test = prepare_data()


# 4. Make predictions on test data
y_pred = model.predict(X_test)


# 5. Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(y_test, y_pred)


# 6. Display results
print("\nModel Evaluation Results")

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# 7. Save evaluation report
os.makedirs("reports", exist_ok=True)

report = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2_Score": float(r2)
}

with open("reports/model_performance.json", "w") as file:
    json.dump(report, file, indent=4)

print("\nEvaluation report saved successfully!")


# 8. Create residual plot
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))

plt.scatter(y_pred, residuals, alpha=0.5)

plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Prices")
plt.ylabel("Residuals")

plt.title("Residual Analysis")

plt.tight_layout()

plt.savefig("reports/residual_plot.png")

plt.close()

print("Residual plot saved successfully!")


# 9. Reload model and test a new prediction
reloaded_model = joblib.load(MODEL_PATH)

sample_prediction = reloaded_model.predict(
    X_test.iloc[[0]]
)

print("\nModel Reload Test Successful!")
print("Sample Predicted Price:", sample_prediction[0])