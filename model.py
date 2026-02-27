from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib
import pickle

# Train a simple model
X, y = load_iris(return_X_y=True)
model = RandomForestClassifier()
model.fit(X, y)

# Save using joblib (recommended for sklearn)
joblib.dump(model, "my-model.joblib")

# Save using pickle
with open("my-model.pkl", "wb") as f:
    pickle.dump(model, f)
