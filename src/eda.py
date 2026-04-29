# src/eda.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración de estilo
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

def plot_target_distribution(df: pd.DataFrame, target_col: str = "quality") -> None:
    """
    Grafica la distribución de la variable objetivo.
    """
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=target_col, palette="viridis")
    plt.title("Distribución de la variable objetivo")
    plt.xlabel(target_col)
    plt.ylabel("Frecuencia")
    plt.show()

    print("Distribución porcentual:")
    print((df[target_col].value_counts(normalize=True).sort_index() * 100).round(2))

def plot_histograms(df: pd.DataFrame, bins: int = 20) -> None:
    """
    Histograma para variables numéricas.
    """
    df.hist(bins=bins, figsize=(18, 12))
    plt.suptitle("Histogramas de variables numéricas", y=1.02)
    plt.tight_layout()
    plt.show()

def plot_boxplots(df: pd.DataFrame) -> None:
    """
    Boxplots para revisar dispersión y outliers.
    """
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    n_cols = 3
    n_rows = int(np.ceil(len(numeric_cols) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        sns.boxplot(x=df[col], ax=axes[i], color="skyblue")
        axes[i].set_title(f"Boxplot - {col}")

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Mapa de correlación.
    """
    corr = df.corr(numeric_only=True)

    plt.figure(figsize=(12, 10))

    sns.heatmap(corr,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                linewidths=0.5,
                cbar_kws={"shrink": .8})

    plt.title("Matriz de Correlación Detallada")
    plt.show()

def plot_quality_relationships(df: pd.DataFrame, features: list, target_col: str = "quality") -> None:
    """
    Boxplots de variables importantes vs quality.
    """
    n_cols = 2
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    axes = axes.flatten()

    for i, feature in enumerate(features):
        sns.boxplot(data=df, x=target_col, y=feature, ax=axes[i], palette="Set2")
        axes[i].set_title(f"{feature} vs {target_col}")

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

def analyze_correlations(df: pd.DataFrame, target_col: str = "quality"):
    """
    Analiza las correlaciones con la variable objetivo.
    """
    corr_with_target = (
        df.corr(numeric_only=True)[target_col]
        .drop(target_col)
        .sort_values(key=lambda x: x.abs(), ascending=False)
    )

    print("Correlación con quality:")
    print(corr_with_target)

    top_features = corr_with_target.head(4).index.tolist()
    return top_features

if __name__ == "__main__":
    # Ejecutar EDA completo
    # Uso: python src/eda.py (desde la raíz del proyecto)
    
    from data_loader import load_data, basic_overview, check_duplicates, clean_data

    DATA_PATH = "WineQT.csv"   # archivo en la raíz del repo

    print("Cargando datos...")
    df = load_data(DATA_PATH)

    print("\n=== Resumen básico ===")
    basic_overview(df)

    print("\n=== Detección de duplicados ===")
    check_duplicates(df, id_col="Id")

    print("\n=== Limpieza de datos ===")
    df_clean = clean_data(df, target_col="quality", id_col="Id")
    print("Shape antes:", df.shape, " Shape después:", df_clean.shape)

    print("\n=== Distribución de la variable objetivo ===")
    plot_target_distribution(df_clean, target_col="quality")

    print("\n=== Histogramas ===")
    plot_histograms(df_clean)

    print("\n=== Boxplots ===")
    plot_boxplots(df_clean)

    print("\n=== Matriz de correlación ===")
    plot_correlation_heatmap(df_clean)

    print