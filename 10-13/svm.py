import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import os

# 1. Generate nonlinear synthetic data
np.random.seed(42)
n = 300
x = np.random.uniform(0, 10, size=n)
y_true = 5 + 0.5 * x + 10 * np.sin(x) + np.random.normal(0, 2, size=n)

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(x.reshape(-1, 1), y_true, test_size=0.2, random_state=42)

# 3. Define and fit SVM regressor
# RBF kernel can capture nonlinear trends
svr = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.2)
svr.fit(X_train, y_train)

# 4. Predictions
y_pred_train = svr.predict(X_train)
y_pred_test = svr.predict(X_test)

# 5. Metrics
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"Train R²: {r2_train:.3f}")
print(f"Test  R²: {r2_test:.3f}")
print(f"Test  MAE: {mae:.3f}")
print(f"Test  RMSE: {rmse:.3f}")

# 6. Save dataset
df = pd.DataFrame({
    "x": x,
    "y_true": y_true,
    "y_pred": svr.predict(x.reshape(-1, 1))
})
csv_path = os.path.join(os.getcwd(), "svm_regression_synthetic.csv")
df.to_csv(csv_path, index=False)
print(f"Saved dataset to: {csv_path}")

# 7. Visualization — model fit
x_plot = np.linspace(0, 10, 500).reshape(-1, 1)
y_plot_pred = svr.predict(x_plot)

plt.figure()
plt.scatter(x, y_true, alpha=0.6, label="Data")
plt.plot(x_plot, y_plot_pred, linewidth=2, label="SVM (RBF kernel) Fit")
plt.title("SVM Regression (RBF) on Nonlinear Synthetic Data")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()

# 8. Predicted vs Actual
plt.figure()
plt.scatter(y_test, y_pred_test, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linewidth=2)
plt.title("Predicted vs Actual (Test Set)")
plt.xlabel("Actual y")
plt.ylabel("Predicted y")
plt.show()

# 9. Residuals vs Fitted
residuals = y_test - y_pred_test
plt.figure()
plt.scatter(y_pred_test, residuals, alpha=0.7)
plt.axhline(0, linewidth=2)
plt.title("Residuals vs Fitted (Test Set)")
plt.xlabel("Predicted y")
plt.ylabel("Residual")
plt.show()
