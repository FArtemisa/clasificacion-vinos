# Wine Quality Classification - Proyecto Modularizado

Este proyecto realiza un análisis exploratorio de datos (EDA) y construye un modelo de aprendizaje automático para clasificar la calidad de los vinos basándose en sus propiedades fisicoquímicas utilizando el dataset `WineQT.csv`.

El objetivo principal de este repositorio es demostrar la **modularización** de un flujo de trabajo de Ciencia de Datos en componentes limpios y reutilizables.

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

## 🛠️ Instalación y Configuración

Se recomienda utilizar un entorno virtual para gestionar las dependencias.

1. **Crear entorno virtual (usando uv):**
   ```bash
   uv venv
   source .venv/bin/activate  # En Linux/macOS
   .venv\Scripts\activate     # En Windows
