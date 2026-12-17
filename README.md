# Data Mining Avanzado 2026 — Examen final

Repositorio del examen final de **Data Mining Avanzado** (Maestría en Ciencia de Datos, Universidad Austral). Profesores: Martín Volpacchio y Ramón López Imizcoz.

| Ejercicios | Tema | Responsable |
| :---- | :---- | :---- |
| 1, 2 y 3 | Redes neuronales, arquitecturas profundas y SVM | Alexis Der Bedrosian |
| 4, 5 y 6 | Validación y data leakage, reducción de dimensionalidad, clustering | Oswaldo Rodríguez |
| 7, 8 y 9 | Métodos de ensamble, algoritmos genéticos, análisis de supervivencia | Vanesa Nuñez |
| 10 | Proyecto integrador: pipeline reutilizable de Machine Learning | Enrique Larrea |

## Estructura

```
proyecto_dma_2026/
  notebooks/        una notebook por ejercicio (Ejercicio_1 a Ejercicio_10)
  src/toolkit.py    funciones reutilizables de todos los ejercicios (Ej. 1 a 7 y 10)
  data/raw/         datos descargados (no se suben al repositorio)
  data/processed/   vacía: el preprocesamiento vive dentro del Pipeline
  reports/          informe del Ejercicio 10; gráficos y tablas que generan las notebooks
  README.md
  requirements.txt          librerías de los Ejercicios 1 a 7 y 10
  requirements-extra.txt    librerías extra de los Ejercicios 2, 8 y 9
```

## Cómo ejecutarlo

**En local (Windows):** abrir una consola en la carpeta del proyecto y correr:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Abrir las notebooks desde la carpeta `notebooks/` y usar *Kernel → Restart Kernel and Run All Cells*.


## Reproducibilidad

Todas las notebooks fijan `SEED = 221717` y se lo pasan a la partición train/test, a los modelos, a la búsqueda de hiperparámetros, a la validación cruzada y a `explain_model()`. El valor 42 que aparece como `random_state` en algunas funciones de `src/toolkit.py` es solo el valor por defecto cuando no se pasa otro.

Las versiones de las librerías están en `requirements.txt`. Con otra versión de scikit-learn pueden cambiar los resultados en el último decimal.
