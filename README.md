# Wine Quality Classification

Este proyecto realiza un análisis exploratorio de datos (EDA) y construye un modelo de aprendizaje automático para clasificar la calidad de los vinos basándose en sus propiedades fisicoquímicas utilizando el dataset `WineQT.csv`.

El objetivo principal de este repositorio es demostrar la **modularización** de un flujo de trabajo de Ciencia de Datos en componentes limpios y reutilizables.

---

## 📁 Estructura del Proyecto

El repositorio está organizado de la siguiente manera:

- `WineQT.csv`: Dataset original con las muestras de vino.
- `requirements.txt`: Lista de librerías necesarias para ejecutar el proyecto.
- `src/`: Carpeta que contiene los módulos del código fuente.
  - `data_loader.py`: Funciones para carga y limpieza inicial de datos.
  - `eda.py`: Lógica para el análisis exploratorio y visualizaciones.
  - `model_utils.py`: Utilidades para el preprocesamiento y evaluación de modelos.
  - `entrenamiento.py`: Script principal para entrenar y guardar el mejor modelo.
  - `prueba.py`: Script para cargar el modelo guardado y realizar la evaluación final.

---

## 🛠️ Requisitos

- Python 3.11.x recomendado (p. ej. 3.11.9 funciona bien).
- Se recomienda usar un entorno virtual.

---

## 🛠️ Instalación y Configuración

Se recomienda utilizar un entorno virtual para gestionar las dependencias.

1. **Crear entorno virtual (usando uv):**
   ```bash
   uv venv
   source .venv/bin/activate  # En Linux/macOS
   .venv\Scripts ctivate     # En Windows
   ```

2. **Instalar dependencias:**
   ```bash
   uv pip install -r requirements.txt
   ```

> Si no usas `uv`, puedes usar `python -m venv .venv` y `pip install -r requirements.txt`.

---

## 🚀 Uso del Proyecto

El flujo de trabajo está diseñado para ejecutarse de forma independiente desde la raíz del proyecto (donde está `WineQT.csv`).

### 1. Análisis Exploratorio (EDA)  
Genera estadísticas descriptivas, histogramas, boxplots y matrices de correlación.

```bash
python src/eda.py
```

### 2. Entrenamiento  
Limpia los datos, compara modelos y guarda el mejor clasificador (`modelo_vinos.pkl`) y los datos de prueba (`datos_prueba.pkl`).

```bash
python src/entrenamiento.py
```

> Ejecuta primero `entrenamiento.py` para generar los archivos que `prueba.py` necesita.

### 3. Evaluación de Prueba  
Carga el modelo guardado y genera el reporte de métricas finales y la matriz de confusión.

```bash
python src/prueba.py
```

---

## 📊 Modelos Evaluados

El proyecto compara el rendimiento de los siguientes algoritmos:

- Regresión Logística  
- K-Nearest Neighbors (KNN)  
- Support Vector Machine (SVM)  
- **Random Forest Classifier** (Seleccionado como el mejor modelo)

La comparación se realiza con validación cruzada estratificada y la métrica principal utilizada para la selección es F1 ponderada.

---

## 📝 Reporte de Problemas (hallazgos)

1. **Atributo `Id`:**  
   La columna `Id` no tenía poder predictivo y podría introducir sesgo; se eliminó en la fase de limpieza.

2. **Desbalance de Clases:**  
   Algunas clases de la variable `quality` tienen pocos ejemplos. Para mitigar esto se utilizó `StratifiedKFold`, división estratificada en train/test y se emplearon métricas F1 ponderadas.

3. **Valores atípicos potenciales:**  
   Se observaron outliers en ciertas variables numéricas; se revisaron mediante boxplots para comprender su impacto.
