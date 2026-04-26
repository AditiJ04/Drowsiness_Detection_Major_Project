import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# load dataset
df = pd.read_csv("dataset/drowsiness_dataset.csv")

X = df[["EAR", "MAR", "Tilt", "Distance"]]
y = df["Label"]

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

def predict_state(ear, mar, tilt, dist_flag):
    return model.predict([[ear, mar, tilt, dist_flag]])[0]


"""
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# 🔥 Generate synthetic data
np.random.seed(42)

X = []
y = []

for _ in range(200):
    # Random realistic values
    ear = np.random.uniform(0.1, 0.35)      # eye aspect ratio
    mar = np.random.uniform(0.2, 0.7)       # mouth aspect ratio
    tilt = np.random.uniform(40, 120)       # head tilt
    dist_flag = np.random.randint(0, 2)     # 0 or 1

    # 🔥 Rule-based labeling (acts like training data)
    if ear < 0.18 or mar > 0.55:
        label = 0   # drowsy
    else:
        label = 1   # alert

    X.append([ear, mar, tilt, dist_flag])
    y.append(label)

# Convert to numpy
X = np.array(X)
y = np.array(y)

# Train model
model = RandomForestClassifier(n_estimators=50)
model.fit(X, y)

# Prediction function
def predict_state(ear, mar, tilt, dist_flag):
    features = np.array([[ear, mar, tilt, dist_flag]])
    return model.predict(features)[0]
    
    """