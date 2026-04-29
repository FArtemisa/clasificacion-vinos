# src/entrenamiento.py
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib
from data_loader import load_data, clean_data
from eda import analyze_correlations
from model_utils import prepare_data, build_preprocessor, evaluate_models, train_final_model

RANDOM_STATE = 42

def main():
    # Carga del dataset
    print("Cargando datos...")
    df = load_data("WineQT.csv")
    
    # Limpieza de datos
    print("Limpiando datos...")
    df_clean = clean_data(df, target_col="quality", id_col="Id")
    
    print("Shape original:", df.shape)
    print("Shape después de limpieza:", df_clean.shape)
    print("Filas eliminadas:", df.shape[0] - df_clean.shape[0])
    
    # Análisis de correlaciones
    print("Analizando correlaciones...")
    top_features = analyze_correlations(df_clean, target_col="quality")
    
    # Preparación de datos para modelado
    X, y = prepare_data(df_clean, target_col="quality")
    preprocessor = build_preprocessor(X)
    
    print("Shape de X:", X.shape)
    print("Shape de y:", y.shape)
    print("Clases:", sorted(y.unique()))
    
    # Comparación de modelos
    print("Evaluando modelos...")
    results_df = evaluate_models(X, y, preprocessor)
    print(results_df)
    
    # División en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )
    
    print("Train:", X_train.shape, y_train.shape)
    print("Test:", X_test.shape, y_test.shape)
    
    # Entrenamiento de modelo final
    print("Entrenando modelo final...")
    final_model = train_final_model(X_train, y_train, preprocessor)
    
    # Guardar el modelo entrenado y los datos de prueba
    print("Guardando modelo y datos de prueba...")
    joblib.dump(final_model, 'modelo_vinos.pkl')
    joblib.dump((X_test, y_test), 'datos_prueba.pkl')
    
    print("Entrenamiento completado. Modelo guardado como 'modelo_vinos.pkl'")
    print("Datos de prueba guardados como 'datos_prueba.pkl'")

if __name__ == "__main__":
    main()