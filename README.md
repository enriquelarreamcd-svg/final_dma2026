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

Tres cosas a tener en cuenta:

- **Ejecutar siempre desde `notebooks/`.** Las notebooks de los Ejercicios 4, 5 y 6 escriben su función en `src/toolkit.py`; la del Ejercicio 4 reescribe el archivo entero. Si se abre una de ellas desde la raíz del proyecto, pisa el toolkit completo. Desde `notebooks/` crean una carpeta `notebooks/src/` aparte (ignorada por git) y no tocan el toolkit del proyecto.
- **Ejercicios 7, 8 y 9 están escritos para Google Colab.** Montan Google Drive y buscan el proyecto en `/content/drive/MyDrive/Examen_Data_mining_2026`. Para correrlos en otra máquina hay que cambiar esa ruta (la variable `ruta_proyecto`). El Ejercicio 9 además necesita el archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` (Telco Customer Churn, IBM), que no se incluye en el repositorio.
- **Ejercicios 2, 8 y 9 usan librerías extra** (`tensorflow`, `pygad`, `lifelines`), que están en `requirements-extra.txt`. `lifelines` pide `pandas < 3`, así que conviene instalarlas en un entorno aparte del principal.

# Ejercicio 10 — Pipeline reutilizable de Machine Learning

Proyecto integrador. Reúne en un solo flujo las funciones de las mini-prácticas (Ejercicios 1 a 7) y lo aplica a dos problemas con datos reales, que combinan variables numéricas y categóricas y tienen valores faltantes:

| Tarea | Dataset | Objetivo | Notebook |
| :---- | :---- | :---- | :---- |
| Clasificación | Adult Income (UCI), 48.842 personas | ¿El ingreso anual supera USD 50.000? | `notebooks/Ejercicio_10_Clasificacion_Adult.ipynb` |
| Regresión | Ames House Prices, 1.460 viviendas | Precio de venta (USD) | `notebooks/Ejercicio_10_Regresion_Ames.ipynb` |

## Etapas del pipeline y función que usa cada una

| Etapa | Función (`src/toolkit.py`) | Ejercicio de origen |
| :---- | :---- | :---- |
| I. Exploración | `resumen_variables(X)` (+ gráficos en la notebook); `explore_2d(X, labels)` opcional | 10 / 5 |
| II. Preprocesamiento | `crear_preprocesador(X)`, `armar_pipeline(preprocesador, estimador, objetivo_log)` | 10 (Nota 2) |
| III. Modelos y espacios de búsqueda | `crear_modelos(tarea)` | 10 |
| IV. Búsqueda de hiperparámetros | `buscar_hiperparametros(...)` (`RandomizedSearchCV`) | 10 |
| V. Validación | `evaluate_model(model, X, y, k=5)` | 4 |
| III–V juntas | `comparar_modelos(X, y, preprocesador, modelos, scoring, ...)` | 10 |
| Prueba final | `evaluar_en_test(modelo, X_train, y_train, X_test, y_test)` | 10 |
| VI. Interpretación | `explain_model(model, X_test, y_test)`, `plot_learning_curves(model, X, y, scoring, cv)` | 7 / 1 |

## Datos

Las notebooks del Ejercicio 10 descargan los datos con `fetch_openml` (si no hay acceso a OpenML, usan una copia del mismo archivo en GitHub) y los guardan en `data/raw/`. Tiempos aproximados: entre 5 y 15 minutos por notebook, según la computadora.

## Cómo usarlo con un dataset nuevo

```py
import sys; sys.path.insert(0, "..")          # raíz del proyecto
from sklearn.model_selection import train_test_split
from src.toolkit import (resumen_variables, crear_preprocesador, crear_modelos,
                         comparar_modelos, evaluar_en_test, explain_model,
                         plot_learning_curves)

# 1. Separar objetivo y variables (DataFrame crudo, con faltantes y texto).
y = datos.pop("objetivo"); X = datos
resumen_variables(X)                             # tipos y % de faltantes

# 2. Reservar un test que no se toca hasta el final.
SEED = 221717
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
#    (en clasificación agregar stratify=y y pasar y a 0/1)

# 3. Preprocesamiento + modelos con sus espacios de búsqueda.
preprocesador = crear_preprocesador(X_train)
modelos = crear_modelos("clasificacion", random_state=SEED)   # o "regresion"

# 4. Búsqueda + validación cruzada de los 4 modelos.
tabla, detalle = comparar_modelos(X_train, y_train, preprocesador, modelos,
                                  scoring="roc_auc", random_state=SEED)
#    regresión: scoring="neg_root_mean_squared_error"
#    Opciones: muestra_busqueda=10_000 si hay muchas filas;
#              objetivo_log=True si el objetivo es un monto muy asimétrico.

# 5. Elegir por validación cruzada, medir en test e interpretar.
mejor_nombre = tabla["AUC_media"].idxmax()       # regresión: tabla["RMSE_media"].idxmin()
mejor, metricas = evaluar_en_test(detalle[mejor_nombre]["busqueda"].best_estimator_,
                                  X_train, y_train, X_test, y_test)
explain_model(mejor, X_test, y_test, random_state=SEED)
plot_learning_curves(detalle[mejor_nombre]["busqueda"].best_estimator_,
                     X_train, y_train, scoring="roc_auc", random_state=SEED)
```

Decisiones que dependen del dominio y conviene revisar en cada dataset nuevo: qué variables sacar (identificadores, pesos muestrales, duplicadas), si un faltante significa "no tiene" (como en Ames) y si algún código numérico es en realidad una categoría.

## Reproducibilidad

Todas las notebooks fijan `SEED = 221717` y se lo pasan a la partición train/test, a los modelos, a la búsqueda de hiperparámetros, a la validación cruzada y a `explain_model()`. El valor 42 que aparece como `random_state` en algunas funciones de `src/toolkit.py` es solo el valor por defecto cuando no se pasa otro.

Las versiones de las librerías están en `requirements.txt`. Con otra versión de scikit-learn pueden cambiar los resultados en el último decimal.
