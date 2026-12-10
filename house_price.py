
import pandas as pd
import numpy as np

# Load housing dataset
data = pd.read_csv("housing.csv")

# Display first 5 rows
print("Housing Dataset:")
print(data.head())

# Dataset information
print("\nDataset Information:")
print(data.info())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Select input features and target
X = data[["Area", "Bedrooms", "Bathrooms", "Age"]]
y = data["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict house prices
y_pred = model.predict(X_test)

# Evaluate model
print("\nModel Training Completed!")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

import pickle

# Save trained model
with open("house_price_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")

