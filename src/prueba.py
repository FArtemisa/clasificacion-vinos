# src/prueba.py
import joblib
from model_utils import evaluate_final_model, plot_feature_importance

def main():
    # Cargar el modelo guardado
    print("Cargando modelo...")
    modelo = joblib.load('modelo_vinos.pkl')
    
    # Cargar datos de prueba
    print("Cargando datos de prueba...")
    X_test, y_test = joblib.load('datos_prueba.pkl')
    
    # Evaluar el modelo en datos de prueba
    print("Evaluando modelo...")
    y_pred = evaluate_final_model(modelo, X_test, y_test)
    
    # Mostrar métricas finales
    print("Reporte de métricas finales:")
    print("- Accuracy: Proporción de predicciones correctas")
    print("- F1-score: Media armónica entre precisión y sensibilidad")
    print("- Reporte de clasificación: Métricas por clase")
    print("- Matriz de confusión: Comparación entre predicciones y valores reales")
    
    # Mostrar importancia de características
    print("Mostrando importancia de variables...")
    plot_feature_importance(modelo, feature_names=X_test.columns.tolist())
    
    print("Evaluación completada.")

if __name__ == "__main__":
    # Ejecutar prueba completo
    # Uso: python src/prueba.py (desde la raíz del proyecto)
    
    import joblib
    from model_utils import evaluate_final_model, plot_feature_importance

    # Cargar el modelo guardado
    print("Cargando modelo...")
    modelo = joblib.load('modelo_vinos.pkl')
    
    # Cargar datos de prueba
    print("Cargando datos de prueba...")
    X_test, y_test = joblib.load('datos_prueba.pkl')
    
    # Evaluar el modelo en datos de prueba
    print("Evaluando modelo...")
    y_pred = evaluate_final_model(modelo, X_test, y_test)
    
    # Mostrar métricas finales
    print("Reporte de métricas finales:")
    print("- Accuracy: Proporción de predicciones correctas")
    print("- F1-score: Media armónica entre precisión y sensibilidad")
    print("- Reporte de clasificación: Métricas por clase")
    print("- Matriz de confusión: Comparación entre predicciones y valores reales")
    
    # Mostrar importancia de características
    print("Mostrando importancia de variables...")
    plot_feature_importance(modelo, feature_names=X_test.columns.tolist())
    
    print("Evaluación completada.")