# Linear Regression on Synthetic Data — generate data, fit a model, plot diagnostics, and save CSV

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# 1) Generate synthetic linear data
np.random.seed(42)              # for reproducibility
n = 200
beta0_true = 5.0                # true intercept
beta1_true = 2.5                # true slope
x = np.random.uniform(0, 10, size=n)
noise = np.random.normal(0, 2.0, size=n)
y = beta0_true + beta1_true * x + noise

# 2) Fit Ordinary Least Squares (closed form with numpy)
X_design = np.column_stack([np.ones(n), x])           # add intercept term
beta_hat, residuals_sum, rank, s = np.linalg.lstsq(X_design, y, rcond=None)
intercept_hat, slope_hat = beta_hat
y_pred = X_design @ beta_hat
residuals = y - y_pred

# 3) Metrics
SSE = np.sum(residuals**2)
SST = np.sum((y - y.mean())**2)
R2 = 1 - SSE / SST
MAE = np.mean(np.abs(residuals))
RMSE = np.sqrt(np.mean(residuals**2))

# 4) Package into a DataFrame and save as CSV
df = pd.DataFrame({
    "x": x,
    "y": y,
    "y_pred": y_pred,
    "residual": residuals
})

csv_path = "linear_regression_synthetic.csv"
df.to_csv(csv_path, index=False)

# 5) Show a preview of the dataset (first 10 rows)
try:
    from ace_tools import display_dataframe_to_user
    display_dataframe_to_user("Linear Regression Synthetic Data (first 10 rows)", df.head(10))
except Exception as e:
    print("Preview of the data (first 10 rows):")
    print(df.head(10).to_string(index=False))

# 6) Print summary to stdout
print(f"True coefficients: intercept={beta0_true:.3f}, slope={beta1_true:.3f}")
print(f"Estimated coefficients: intercept={intercept_hat:.3f}, slope={slope_hat:.3f}")
print(f"R^2={R2:.4f}, MAE={MAE:.3f}, RMSE={RMSE:.3f}")
print(f"Saved CSV to: {csv_path}")

# 7) Plots (each chart in its own figure; no seaborn; no explicit colors)
# Plot A: Scatter of data with fitted regression line
plt.figure()
order = np.argsort(x)
plt.scatter(x, y, alpha=0.8, label="Data")
plt.plot(x[order], y_pred[order], linewidth=2, label="Fitted line")
plt.title("Linear Regression on Synthetic Data: Data and Fitted Line")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()

# Plot B: Predicted vs. Actual with identity line
plt.figure()
plt.scatter(y, y_pred, alpha=0.8, label="Predictions")
miny = float(np.min([y.min(), y_pred.min()]))
maxy = float(np.max([y.max(), y_pred.max()]))
plt.plot([miny, maxy], [miny, maxy], linewidth=2, label="Ideal (y = x)")
plt.title("Predicted vs. Actual")
plt.xlabel("Actual y")
plt.ylabel("Predicted y")
plt.legend()
plt.show()

# Plot C: Residuals vs. Fitted with zero line
plt.figure()
plt.scatter(y_pred, residuals, alpha=0.8, label="Residuals")
plt.axhline(0, linewidth=2, label="Zero error")
plt.title("Residuals vs. Fitted")
plt.xlabel("Fitted values (y_pred)")
plt.ylabel("Residuals")
plt.legend()
plt.show()
