import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os

# 1. Generate synthetic nonlinear data
np.random.seed(42)
n = 300
x = np.random.uniform(0, 10, size=n)
# True relationship: nonlinear (sinusoidal + linear component)
y_true = 5 + 0.5 * x + 10 * np.sin(x) + np.random.normal(0, 2, size=n)

# 2. Train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x.reshape(-1, 1), y_true, test_size=0.2, random_state=42)

# 3. Fit Random Forest model
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# 4. Predictions and metrics
y_pred_train = rf.predict(X_train)
y_pred_test = rf.predict(X_test)

r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"Train R²: {r2_train:.3f}")
print(f"Test  R²: {r2_test:.3f}")
print(f"Test  MAE: {mae:.3f}")
print(f"Test  RMSE: {rmse:.3f}")

# 5. Save dataset
df = pd.DataFrame({
    "x": x,
    "y_true": y_true,
    "y_pred": rf.predict(x.reshape(-1, 1))
})

csv_path = os.path.join(os.getcwd(), "random_forest_synthetic.csv")
df.to_csv(csv_path, index=False)
print(f"Saved dataset to: {csv_path}")

# 6. Visualization — model fit
x_plot = np.linspace(0, 10, 500).reshape(-1, 1)
y_plot_pred = rf.predict(x_plot)

plt.figure()
plt.scatter(x, y_true, alpha=0.6, label="Data")
plt.plot(x_plot, y_plot_pred, linewidth=2, label="Random Forest Fit")
plt.title("Random Forest Regression on Nonlinear Synthetic Data")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()

# 7. Predicted vs Actual
plt.figure()
plt.scatter(y_test, y_pred_test, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linewidth=2)
plt.title("Predicted vs Actual (Test Set)")
plt.xlabel("Actual y")
plt.ylabel("Predicted y")
plt.show()

# 8. Residuals vs Fitted
residuals = y_test - y_pred_test
plt.figure()
plt.scatter(y_pred_test, residuals, alpha=0.7)
plt.axhline(0, linewidth=2)
plt.title("Residuals vs Fitted (Test Set)")
plt.xlabel("Predicted y")
plt.ylabel("Residual")
plt.show()
