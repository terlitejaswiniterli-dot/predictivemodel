import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

github_raw_url = "https://raw.githubusercontent.com/terlitejaswiniterli-dot/predictivemodel/refs/heads/main/ecommersedataset.csv"

print("Connecting to GitHub to fetch dataset...")
try:
    df = pd.read_csv(github_raw_url)
    print("--- Dataset successfully loaded from GitHub! ---\n")
except Exception as e:
    print(f"Error loading file from GitHub: {e}")
    print(
        "Please verify your link starts with 'https://raw.githubusercontent.com/'"
    )
    exit()

print("--- Dataset Preview ---")
print(df.head(), "\n")

features = ["Age", "Annual_Income_k", "Time_On_Site_Mins"]
X = df[features]

y_reg = df["Total_Spent"]
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

lin_reg = LinearRegression()
lin_reg.fit(X_train_r, y_train_r)
y_pred_r = lin_reg.predict(X_test_r)

print("=== 1. LINEAR REGRESSION RESULTS ===")
print(f"Mean Absolute Error (MAE): ${mean_absolute_error(y_test_r, y_pred_r):.2f}")
print(f"R² Score (Variance Explained): {r2_score(y_test_r, y_pred_r):.4f}\n")

y_clf = df["Made_Purchase"]
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

dt_model.fit(X_train_c, y_train_c)
y_pred_dt = dt_model.predict(X_test_c)

rf_model.fit(X_train_c, y_train_c)
y_pred_rf = rf_model.predict(X_test_c)
y_prob_rf = rf_model.predict_proba(X_test_c)[:, 1]

print("=== 2. DECISION TREE RESULTS ===")
print(
    f"Decision Tree Accuracy: {dt_model.score(X_test_c, y_test_c)*100:.2f}%\n"
)

print("=== 3. RANDOM FOREST CLASSIFICATION RESULTS ===")
print(classification_report(y_test_c, y_pred_rf, target_names=["No Buy", "Buy"]))


print("Generating project evaluation charts...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cm = confusion_matrix(y_test_c, y_pred_rf)
cm_disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Buy", "Buy"])
cm_disp.plot(ax=axes[0], cmap="Blues")
axes[0].set_title("Confusion Matrix (Random Forest Classifier)")


fpr, tpr, _ = roc_curve(y_test_c, y_prob_rf)
axes[1].plot(
    fpr, tpr, color="darkorange", lw=2, label="Random Forest Model Curve"
)
axes[1].plot(
    [0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Baseline Guess"
)
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("Receiver Operating Characteristic (ROC) Curve")
axes[1].legend(loc="lower right")


plt.tight_layout()
plt.show()