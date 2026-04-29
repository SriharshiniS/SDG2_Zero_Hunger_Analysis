import pandas as pd
import os

print("🔄 Monitoring...")

file = "logs/predictions.csv"

# Check file exists
if not os.path.exists(file):
    print("❌ No prediction logs found yet!")
    exit()

df = pd.read_csv(file)

print(f"Total predictions: {len(df)}")

print("\n📊 Feature means:")
print(df.mean(numeric_only=True))

# ✅ Correct column name
if 'prediction' in df.columns:
    if df['prediction'].mean() > 50:
        print("⚠️ High food insecurity trend detected!")

print("✅ Monitoring done")