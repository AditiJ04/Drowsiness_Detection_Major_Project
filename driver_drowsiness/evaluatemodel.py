import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# load dataset
df = pd.read_csv("dataset/drowsiness_dataset.csv")

X = df[["EAR", "MAR", "Tilt", "Distance"]]
y = df["Label"]

# 🔥 split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# predict
y_pred = model.predict(X_test)

# metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))