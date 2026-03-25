import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)

data = pd.DataFrame({
    'total_energy': np.random.uniform(1000, 5000, 100),
    'power_usage': np.random.uniform(200, 800, 100),
    'voltage': np.random.uniform(220, 240, 100),
    'energy_efficiency': np.random.uniform(0.1, 1.0, 100)
})

X = data[['total_energy', 'power_usage', 'voltage']]
y = data['energy_efficiency']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scalers = {
    'MinMax': MinMaxScaler(),
    'Standard': StandardScaler(),
    'Robust': RobustScaler()
}

results = {}

for method, scaler in scalers.items():
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[method] = {'MSE': mse, 'R2 Score': r2}

print("Model Performance with Different Scaling Methods:\n")
for method, metrics in results.items():
    print(f"{method} Scaling:")
    print(f"  Mean Squared Error: {metrics['MSE']:.4f}")
    print(f"  R2 Score: {metrics['R2 Score']:.4f}\n")

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
scaling_methods = list(scalers.keys())

for i, feature in enumerate(X.columns):
    sns.histplot(X[feature], ax=axes[i][0], kde=True, color='skyblue')
    axes[i][0].set_title(f"Original - {feature}")
    
    for j, method in enumerate(scaling_methods):
        scaler = scalers[method]
        scaled_data = pd.DataFrame(
            scaler.fit_transform(X), columns=X.columns
        )
        sns.histplot(scaled_data[feature], ax=axes[i][j+1], kde=True)
        axes[i][j+1].set_title(f"{method} Scaled - {feature}")

plt.tight_layout()
plt.show()