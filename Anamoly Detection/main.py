import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("kdd.csv")  # change name if needed
print("Dataset Loaded!")
print(df.head())

# The KDD dataset has 'label' or 'class' column at the end
# Convert labels: normal = 0, anomaly = 1
label_col = df.columns[-1]  # last column name
df[label_col] = df[label_col].replace({
    'normal': 0,
    'anomaly': 1,
    'attack': 1
})

# Encode any categorical columns
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = LabelEncoder().fit_transform(df[col])

# Split features and labels
X = df.drop(label_col, axis=1)
y = df[label_col]

# Train Isolation Forest
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X)

# Predict anomalies: -1 = anomaly, 1 = normal
y_pred = model.predict(X)

# Convert to 0/1 like actual labels
y_pred = [1 if p == -1 else 0 for p in y_pred]

# Show evaluation
print("\n--- MODEL RESULTS ---")
print(classification_report(y, y_pred))

# TEST EXAMPLE
sample = X.iloc[0:1]
pred = model.predict(sample)[0]
print("\nSample Prediction:", "Anomaly" if pred == -1 else "Normal")
