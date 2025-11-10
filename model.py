import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle
import numpy as np

# 1. Load dataset
FILE_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
data = pd.read_csv(FILE_PATH)

# --- Preprocessing and Fixes ---

# Fix 1: Remove the unique customerID column, as it has no predictive value
data = data.drop('customerID', axis=1)

# Fix 2: Handle 'TotalCharges' data type issue (empty strings ' ' should be NaN)
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
# Drop rows with NaN in TotalCharges (11 out of 7043, cleanest approach)
data.dropna(subset=['TotalCharges'], inplace=True)

# 2. One-Hot Encoding
# This converts all categorical columns (including 'Churn') into numeric form.
data = pd.get_dummies(data, drop_first=True)

# Fix 3: Separate features (X) and target (y) using the CORRECT column name
# The target is now 'Churn_Yes' after encoding.
X = data.drop("Churn_Yes", axis=1)
y = data["Churn_Yes"]

# --- Model Training ---

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Logistic Regression Model
# Increased max_iter for proper convergence on this dataset
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# 6. Save the model
MODEL_FILE = 'logistic_regression_model.pkl'
pickle.dump(model, open(MODEL_FILE, 'wb'))
print(f"Model successfully trained and saved as '{MODEL_FILE}'")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
