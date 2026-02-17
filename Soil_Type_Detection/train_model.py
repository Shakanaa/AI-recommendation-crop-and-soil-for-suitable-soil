import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# ===============================
# Ensure model folder exists
# ===============================
os.makedirs("model", exist_ok=True)

# ===============================
# Load Dataset
# ===============================
df = pd.read_csv("dataset/soil_data.csv")

# ===============================
# Features & Target
# ===============================
X = df[['N', 'P', 'K', 'pH']]
y = df['Soil_Type']

# ===============================
# Encode Labels
# ===============================
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# ===============================
# Train Model
# ===============================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X, y_encoded)

# ===============================
# Save Model
# ===============================
joblib.dump(model, "model/soil_model.pkl")
joblib.dump(encoder, "model/label_encoder.pkl")

print("✅ Model retrained & saved (4 features: N, P, K, pH)")
print("Model expects features:", model.n_features_in_)
