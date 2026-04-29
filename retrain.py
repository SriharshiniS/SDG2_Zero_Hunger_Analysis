import pandas as pd
import subprocess

print("🔄 Retraining...")

old = pd.read_csv("food_security.csv")

try:
    new = pd.read_csv("data/new_data.csv")
    df = pd.concat([old, new], ignore_index=True)
except:
    df = old

df.to_csv("food_security.csv", index=False)

subprocess.run(["python", "model.py"])

print("🎉 Retrained successfully")