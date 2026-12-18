import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Iris Dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")
target_names = iris.target_names

print("Dataset Shape:", X.shape)
print("Target Classes:", list(target_names))
print("\nFirst 5 rows:")
print(X.head())

# 2. Same Stratified Train/Test Split for Fair Comparison
# stratify=y ensures equal class proportions in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Define the Three Models
# KNN benefits from feature scaling, so we wrap it in a StandardScaler pipeline
models = {
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

# 4. Train, Predict, and Evaluate Each Model
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names)
    
    results[name] = acc
    
    print("=" * 60)
    print(f"Model: {name}")
    print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

# 5. Summary Comparison
print("=" * 60)
print("Accuracy Comparison Summary:")
for name, acc in results.items():
    print(f"  - {name}: {acc:.4f}")