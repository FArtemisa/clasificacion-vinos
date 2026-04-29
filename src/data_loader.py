# src/data_loader.py
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

def load_data(path: str) -> pd.DataFrame:
    """
    Carga el dataset desde un CSV.
    """
    df = pd.read_csv(path)
    return df

def basic_overview(df: pd.DataFrame) -> None:
    """
    Muestra información general del dataset.
    """
    print("Shape:", df.shape)
    print("\nColumnas:")
    print(df.columns.tolist())
    print("\nTipos de datos:")
    print(df.dtypes)
    print("\nValores nulos por columna:")
    print(df.isnull().sum())
    print("\nPrimeras 5 filas:")
    print(df.head())

def check_duplicates(df: pd.DataFrame, id_col: str = "Id") -> None:
    """
    Revisa duplicados exactos y duplicados ignorando el ID.
    """
    full_duplicates = df.duplicated().sum()
    print(f"Duplicados exactos: {full_duplicates}")

    if id_col in df.columns:
        dup_wo_id = df.drop(columns=[id_col]).duplicated().sum()
        print(f"Duplicados ignorando '{id_col}': {dup_wo_id}")

def clean_data(df: pd.DataFrame, target_col: str = "quality", id_col: str = "Id") -> pd.DataFrame:
    """
    Limpieza básica:
    - elimina duplicados ignorando Id
    - elimina columna Id porque no aporta al modelo
    """
    df_clean = df.copy()

    if id_col in df_clean.columns:
        df_clean = df_clean.drop_duplicates(subset=[c for c in df_clean.columns if c != id_col])

    if id_col in df_clean.columns:
        df_clean = df_clean.drop(columns=[id_col])

    return df_clean