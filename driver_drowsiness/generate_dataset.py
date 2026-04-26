import numpy as np
import pandas as pd

np.random.seed(42)

data = []

for _ in range(2000):
    ear = np.random.uniform(0.1, 0.35)
    mar = np.random.uniform(0.2, 0.7)
    tilt = np.random.uniform(40, 120)
    dist_flag = np.random.randint(0, 2)

    # labeling logic
    if ear < 0.18 or mar > 0.55 or tilt < 60:
        label = 0   # drowsy
    else:
        label = 1   # alert

    data.append([ear, mar, tilt, dist_flag, label])

df = pd.DataFrame(data, columns=["EAR", "MAR", "Tilt", "Distance", "Label"])

df.to_csv("dataset/drowsiness_dataset.csv", index=False)

print("Dataset created successfully!")