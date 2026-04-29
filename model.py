import pandas as pd
import numpy as np
import pickle

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

print("🔄 Loading dataset...")

df = pd.read_csv("food_security.csv", low_memory=False)

df.columns = df.columns.str.strip().str.lower()
df = df.loc[:, ~df.columns.str.contains('unnamed')]

features = [
    'gdp_per_capita_usd',
    'food_production_index',
    'inflation_consumer_prices_pct',
    'population_total',
    'agricultural_land_pct',
    'undernourishment_pct'
]

target = 'food_insecurity_rate'

# Check columns
missing = [c for c in features + [target] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[features + [target]]

# Convert to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Keep only valid target
df = df.dropna(subset=[target])

print(f"✅ Rows after cleaning: {df.shape[0]}")

if df.shape[0] == 0:
    raise ValueError("No valid data!")

# Classification label
df['food_shortage'] = df[target].apply(lambda x: 1 if x > 20 else 0)

X = df[features]
y_reg = df[target]
y_clf = df['food_shortage']

# Impute + scale
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

scaler = StandardScaler()
X = scaler.fit_transform(X)

print("🔄 Training models...")

model_reg = RandomForestRegressor(n_estimators=100, random_state=42)
model_reg.fit(X, y_reg)

model_clf = RandomForestClassifier(n_estimators=100, random_state=42)
model_clf.fit(X, y_clf)

# Save
pickle.dump(model_reg, open("model_reg.pkl", "wb"))
pickle.dump(model_clf, open("model_clf.pkl", "wb"))
pickle.dump(imputer, open("imputer.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(features, open("feature_columns.pkl", "wb"))

print("🎉 Models saved!")