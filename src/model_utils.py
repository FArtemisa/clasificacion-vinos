# src/model_utils.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42

def prepare_data(df: pd.DataFrame, target_col: str = "quality"):
    """
    Separa X e y.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def build_preprocessor(X: pd.DataFrame):
    """
    Preprocesamiento numérico.
    """
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                    ]
                ),
                numeric_features
            )
        ]
    )

    return preprocessor

def evaluate_models(X, y, preprocessor):
    """
    Evalúa varios modelos con validación cruzada.
    """
    models = {
        "LogisticRegression": LogisticRegression(max_iter=3000),
        "KNN": KNeighborsClassifier(n_neighbors=9),
        "SVM": SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            random_state=RANDOM_STATE,
            class_weight="balanced_subsample"
        )
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for name, model in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

        scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1_weighted")
        results.append({
            "Modelo": name,
            "F1_weighted_mean": scores.mean(),
            "F1_weighted_std": scores.std()
        })

    results_df = pd.DataFrame(results).sort_values(by="F1_weighted_mean", ascending=False)
    return results_df

def train_final_model(X_train, y_train, preprocessor):
    """
    Entrena el modelo final.
    """
    final_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=400,
                random_state=RANDOM_STATE,
                class_weight="balanced_subsample"
            ))
        ]
    )
    final_model.fit(X_train, y_train)
    return final_model

def evaluate_final_model(model, X_test, y_test):
    """
    Evalúa el modelo final en el conjunto de prueba.
    """
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 weighted: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=sorted(y_test.unique()))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(y_test.unique()))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Matriz de confusión")
    plt.show()

    return y_pred

def plot_feature_importance(model, feature_names: list):
    """
    Muestra importancia de variables para RandomForest.
    """
    rf = model.named_steps["model"]
    importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances.values, y=importances.index, palette="mako")
    plt.title("Importancia de variables")
    plt.xlabel("Importancia")
    plt.ylabel("Variable")
    plt.show()

    print(importances)