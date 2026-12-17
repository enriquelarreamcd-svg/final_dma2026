"""Herramientas del examen de Data Mining Avanzado.

Reúno acá las funciones reutilizables de las mini-prácticas para poder
importarlas desde el proyecto integrador (Ejercicio 10). Cada ejercicio queda
en un bloque delimitado por marcadores de INICIO y FIN, igual que en los
notebooks: así cada notebook puede reemplazar solo su bloque sin tocar el resto.

Funciones disponibles:
    Ej. 1  plot_learning_curves(model, X, y, scoring=None, cv=5)
    Ej. 2  crear_ventanas(serie, n_pasos=12)
           contar_parametros_lstm(n_unidades, n_features)
           plot_prediccion_vs_real(fechas, real, predicciones)
    Ej. 3  plot_decision_boundary(model, X, y)
    Ej. 4  evaluate_model(model, X, y, k=5)        (clasificación y regresión)
    Ej. 5  explore_2d(X, labels=None)
    Ej. 6  profile_clusters(X, labels)
    Ej. 7  explain_model(model, X_test, y_test)
    Ej. 10 resumen_variables(X)
           crear_preprocesador(X)
           crear_modelos(tarea)
           armar_pipeline(preprocesador, estimador, objetivo_log=False)
           buscar_hiperparametros(modelo, espacio, X, y, scoring)
           comparar_modelos(X, y, preprocesador, modelos, scoring)
           evaluar_en_test(modelo, X_train, y_train, X_test, y_test)
"""

# ===== INICIO EJERCICIO 1: plot_learning_curves =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve


def plot_learning_curves(model, X, y, scoring=None, cv=5, train_sizes=None,
                         title=None, ax=None, random_state=42):
    """Grafico la curva de aprendizaje de cualquier modelo de scikit-learn.

    Entreno el modelo con subconjuntos cada vez más grandes y mido el puntaje en
    entrenamiento y en validación cruzada. Conviene pasar un Pipeline, así el
    preprocesamiento se ajusta dentro de cada fold. scoring es una métrica de
    scikit-learn (None usa la del modelo: accuracy o R²) y cv puede ser un entero
    o un objeto de validación cruzada. Con ax dibujo en un eje ya creado.

    Devuelvo un DataFrame con una fila por tamaño de entrenamiento y las columnas
    n_train, train_mean, train_std, val_mean, val_std y gap (train - validación).
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 5)

    # learning_curve entrena el modelo para cada tamaño y cada fold. Con
    # shuffle=True mezclo antes de recortar, para que los subconjuntos chicos
    # no sean solo las primeras filas del dataset.
    n_train, train_scores, val_scores = learning_curve(
        model, X, y,
        train_sizes=train_sizes,
        cv=cv,
        scoring=scoring,
        shuffle=True,
        random_state=random_state,
        n_jobs=-1,
    )

    # Resumo los folds de cada tamaño con su media y su desvío.
    resultados = pd.DataFrame({
        "n_train": n_train,
        "train_mean": train_scores.mean(axis=1),
        "train_std": train_scores.std(axis=1),
        "val_mean": val_scores.mean(axis=1),
        "val_std": val_scores.std(axis=1),
    })
    # La brecha entre entrenamiento y validación es mi señal de sobreajuste.
    resultados["gap"] = resultados["train_mean"] - resultados["val_mean"]

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    for prefijo, etiqueta, color in [("train", "Entrenamiento", "tab:blue"),
                                     ("val", "Validación", "tab:orange")]:
        media = resultados[f"{prefijo}_mean"]
        desvio = resultados[f"{prefijo}_std"]
        ax.plot(n_train, media, "o-", color=color, label=etiqueta)
        # Banda de ±1 desvío: cuánto varía el puntaje entre folds.
        ax.fill_between(n_train, media - desvio, media + desvio,
                        color=color, alpha=0.15)
    ax.set_title(title or type(model).__name__)
    ax.set_xlabel("Cantidad de ejemplos de entrenamiento")
    ax.set_ylabel(scoring or "Puntaje del modelo")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    return resultados
# ===== FIN EJERCICIO 1: plot_learning_curves =====

# ===== INICIO EJERCICIO 2: series de tiempo con LSTM =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def crear_ventanas(serie, n_pasos=12):
    """Convierto una serie de tiempo en pares (ventana -> valor siguiente).

    Devuelvo X con forma (ejemplos, n_pasos, 1), que es la que espera una capa
    LSTM de Keras (muestras, pasos de tiempo, variables por paso), e y con el
    valor que sigue a cada ventana. Ejemplo: [1, 2, 3, 4, 5] con n_pasos=3 da
    [1, 2, 3] -> 4 y [2, 3, 4] -> 5.
    """
    valores = np.asarray(serie, dtype=float)
    n_ejemplos = len(valores) - n_pasos
    if n_ejemplos <= 0:
        raise ValueError("La serie tiene que ser más larga que n_pasos.")
    # La ventana i son los valores i ... i+n_pasos-1 y su objetivo es el siguiente.
    X = np.array([valores[i:i + n_pasos] for i in range(n_ejemplos)])
    y = valores[n_pasos:]
    # Agrego un eje final de tamaño 1: hay una sola variable por paso de tiempo.
    return X[..., np.newaxis], y


def contar_parametros_lstm(n_unidades, n_features):
    """Calculo a mano los parámetros entrenables de una capa LSTM.

    La celda tiene 4 bloques (compuerta de olvido, de entrada, candidata y de
    salida). Cada uno tiene una matriz W (n_features x n_unidades) para la
    entrada, una matriz U (n_unidades x n_unidades) para el estado anterior y
    un vector de sesgos b (n_unidades):
        total = 4 * (n_features * n_unidades + n_unidades**2 + n_unidades)
    Devuelvo un diccionario con cada término y el total.
    """
    pesos_entrada = n_features * n_unidades
    pesos_recurrentes = n_unidades * n_unidades
    sesgos = n_unidades
    por_bloque = pesos_entrada + pesos_recurrentes + sesgos
    return {
        "pesos_entrada (W)": 4 * pesos_entrada,
        "pesos_recurrentes (U)": 4 * pesos_recurrentes,
        "sesgos (b)": 4 * sesgos,
        "por_bloque": por_bloque,
        "total": 4 * por_bloque,
    }


def plot_prediccion_vs_real(fechas, real, predicciones, titulo=None, ax=None):
    """Grafico los valores reales contra una o más predicciones y mido sus errores.

    predicciones es un diccionario {nombre_del_modelo: valores_predichos}, así
    puedo comparar varios modelos en el mismo gráfico. Devuelvo un DataFrame con
    RMSE, MAE (en las unidades de la serie) y MAPE (en %) para cada modelo.
    """
    real = np.asarray(real, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    ax.plot(fechas, real, "o-", color="black", lw=2, label="Real")

    metricas = []
    for nombre, pred in predicciones.items():
        pred = np.asarray(pred, dtype=float)
        error = pred - real
        metricas.append({
            "modelo": nombre,
            "RMSE": np.sqrt(np.mean(error ** 2)),
            "MAE": np.mean(np.abs(error)),
            "MAPE (%)": np.mean(np.abs(error) / np.abs(real)) * 100,
        })
        ax.plot(fechas, pred, "s--", label=nombre)

    ax.set_title(titulo or "Predicción vs. valores reales")
    ax.grid(alpha=0.3)
    ax.legend()
    return pd.DataFrame(metricas).set_index("modelo")
# ===== FIN EJERCICIO 2: series de tiempo con LSTM =====

# ===== INICIO EJERCICIO 3: plot_decision_boundary =====
import numpy as np
import matplotlib.pyplot as plt


def plot_decision_boundary(model, X, y, ax=None, title=None, resolucion=300,
                           mostrar_margenes=True):
    """Dibujo la frontera de decisión de un clasificador binario de 2 variables.

    model tiene que estar entrenado (puede ser un Pipeline) y X, y tienen que ser
    los mismos datos con los que lo entrené, porque los índices de los vectores
    soporte se refieren a esas filas. Si el modelo es una SVM, marco los vectores
    soporte con círculos negros y, si tiene decision_function, dibujo también los
    bordes del margen (donde vale -1 y +1). Devuelvo la cantidad de vectores
    soporte, o None si el modelo no es una SVM.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    # Armo una grilla que cubre los datos y le pido al modelo que prediga en
    # cada punto: así "pinto" la región que asigna a cada clase.
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolucion),
                         np.linspace(y_min, y_max, resolucion))
    grilla = np.c_[xx.ravel(), yy.ravel()]

    if hasattr(model, "decision_function"):
        # decision_function es la distancia (con signo) a la frontera:
        # 0 es la frontera y -1 / +1 son los bordes de la "calle".
        z = model.decision_function(grilla).reshape(xx.shape)
        ax.contourf(xx, yy, z > 0, levels=[-0.5, 0.5, 1.5],
                    colors=["tab:blue", "tab:orange"], alpha=0.15)
        niveles = [-1, 0, 1] if mostrar_margenes else [0]
        estilos = ["--", "-", "--"] if mostrar_margenes else ["-"]
        ax.contour(xx, yy, z, levels=niveles, colors="k",
                   linestyles=estilos, linewidths=[1, 1.8, 1][:len(niveles)])
    else:
        z = model.predict(grilla).reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5],
                    colors=["tab:blue", "tab:orange"], alpha=0.15)

    for clase, color in [(0, "tab:blue"), (1, "tab:orange")]:
        ax.scatter(X[y == clase, 0], X[y == clase, 1], s=14, color=color,
                   edgecolors="none", label=f"Clase {clase}")

    # Los vectores soporte los guarda el último paso del Pipeline en support_.
    estimador = model[-1] if hasattr(model, "steps") else model
    n_soporte = None
    if hasattr(estimador, "support_"):
        indices = estimador.support_
        n_soporte = len(indices)
        ax.scatter(X[indices, 0], X[indices, 1], s=60, facecolors="none",
                   edgecolors="black", linewidths=0.8, label="Vectores soporte")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    return n_soporte
# ===== FIN EJERCICIO 3: plot_decision_boundary =====

# ===== INICIO EJERCICIO 4: evaluate_model =====
import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate


def evaluate_model(model, X, y, k=5, n_jobs=1, random_state=42):
    """Devuelvo la media y el desvío de las métricas de validación en k folds.

    model puede ser un clasificador, un regresor o un Pipeline de scikit-learn.
    Las transformaciones se ajustan en cada fold cuando están en el Pipeline.

    - Clasificación binaria: accuracy, F1 y AUC, con folds estratificados.
      Si las etiquetas no son 0/1 (por ejemplo "<=50K" y ">50K" en Adult),
      tomo como clase positiva la segunda en orden alfabético.
    - Regresión (ampliación para el Ejercicio 10): RMSE, MAE y R², con folds
      comunes mezclados.
    random_state es la semilla con la que mezclo los folds (por defecto 42,
    la del Ej. 4; el Ej. 10 le pasa su propia semilla).
    """
    if not isinstance(k, int) or k < 2:
        raise ValueError("k debe ser un entero mayor o igual que 2")

    if is_classifier(model):
        clases = np.unique(y)
        if len(clases) != 2:
            raise ValueError("Para clasificación, la función está pensada para dos clases.")
        # Paso las etiquetas a 0/1 para que F1 y AUC sepan cuál es la positiva.
        y_eval = (np.asarray(y) == clases[1]).astype(int)
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        metricas = {"accuracy": "accuracy", "F1": "f1", "AUC": "roc_auc"}
    else:
        y_eval = np.asarray(y, dtype=float)
        cv = KFold(n_splits=k, shuffle=True, random_state=random_state)
        metricas = {"RMSE": "neg_root_mean_squared_error",
                    "MAE": "neg_mean_absolute_error",
                    "R2": "r2"}

    resultados = cross_validate(model, X, y_eval, cv=cv, scoring=metricas,
                                n_jobs=n_jobs)

    filas = []
    for nombre in metricas:
        valores = resultados["test_" + nombre]
        # scikit-learn devuelve los errores con signo negativo ("más alto es
        # mejor"); los doy vuelta para informarlos en sus unidades.
        if nombre in ("RMSE", "MAE"):
            valores = -valores
        # Resumo los resultados de los folds, usando el desvío muestral.
        filas.append({"metrica": nombre,
                      "media": np.mean(valores),
                      "desvio_estandar": np.std(valores, ddof=1)})
    return pd.DataFrame(filas)
# ===== FIN EJERCICIO 4: evaluate_model =====

# ===== INICIO EJERCICIO 5: explore_2d =====
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def explore_2d(X, labels=None, max_muestras=3000):
    """Proyecto el mismo dataset con PCA, Kernel PCA (RBF) y t-SNE.

    labels solo sirve para poner los colores; no interviene en los ajustes.
    Devuelvo las tres proyecciones y la varianza explicada por PCA.
    Si X tiene más de max_muestras filas, tomo una muestra al azar (semilla 42),
    porque Kernel PCA y t-SNE crecen mucho en memoria y tiempo con n
    (ampliación para el Ejercicio 10; con Digits no cambia nada).
    """
    # Si X viene de un ColumnTransformer con one-hot, puede ser una matriz dispersa.
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 6 or X.shape[1] < 2:
        raise ValueError("X debe contener al menos 6 observaciones y 2 variables.")
    if not np.isfinite(X).all():
        raise ValueError("X debe ser numérico y no puede contener valores faltantes.")
    if labels is not None:
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != len(X):
            raise ValueError("Necesito una etiqueta por cada observación.")

    if len(X) > max_muestras:
        indices = np.random.default_rng(42).choice(len(X), size=max_muestras, replace=False)
        X = X[indices]
        labels = labels[indices] if labels is not None else None
        print(f"Uso una muestra de {max_muestras} filas para las proyecciones.")

    # Escalo una sola vez para comparar las tres proyecciones en las mismas condiciones.
    X_std = StandardScaler().fit_transform(X)

    # PCA: una proyección lineal. También me permite medir la varianza explicada.
    pca = PCA(n_components=2)
    puntos_pca = pca.fit_transform(X_std)

    # Kernel PCA: uso RBF para considerar relaciones no lineales.
    kpca = KernelPCA(n_components=2, kernel="rbf",
                     gamma=1 / X.shape[1], eigen_solver="arpack")
    puntos_kpca = kpca.fit_transform(X_std)

    # t-SNE: fijo los parámetros y la semilla para poder repetir los gráficos.
    perplejidad = min(30, max(2, (len(X) - 1) // 3))
    tsne = TSNE(n_components=2, perplexity=perplejidad, init="pca",
                learning_rate="auto", max_iter=1000, random_state=42)
    puntos_tsne = tsne.fit_transform(X_std)

    proyecciones = {
        "PCA": puntos_pca,
        "Kernel PCA (RBF)": puntos_kpca,
        "t-SNE": puntos_tsne,
    }

    # Muestro los tres métodos con el mismo tamaño de puntos y colores por clase.
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    if labels is None:
        indices_clases = None
    else:
        clases, indices_clases = np.unique(labels, return_inverse=True)
        mapa_colores = plt.get_cmap("tab10", len(clases))

    for ax, (nombre, puntos) in zip(axes, proyecciones.items()):
        if indices_clases is None:
            ax.scatter(puntos[:, 0], puntos[:, 1], s=11, alpha=0.75)
        else:
            scatter = ax.scatter(puntos[:, 0], puntos[:, 1],
                                 c=indices_clases, cmap=mapa_colores,
                                 vmin=-0.5, vmax=len(clases) - 0.5,
                                 s=11, alpha=0.75)
        ax.set_title(nombre, fontsize=13)
        ax.set_xlabel("Dimensión 1")
        ax.set_ylabel("Dimensión 2")
        ax.grid(alpha=0.15)

    # Las etiquetas no se usan para construir las proyecciones: solo para colorear.
    if labels is not None:
        barra = fig.colorbar(scatter, ax=axes, ticks=np.arange(len(clases)),
                            shrink=0.8, pad=0.02)
        barra.ax.set_yticklabels([str(c) for c in clases])
        barra.set_label("Clase")
    else:
        fig.tight_layout()
    plt.show()

    varianza = pca.explained_variance_ratio_
    print(f"PCA - primera componente: {varianza[0]:.2%}")
    print(f"PCA - segunda componente: {varianza[1]:.2%}")
    print(f"PCA - total de las dos componentes: {varianza.sum():.2%}")

    return {"proyecciones": proyecciones, "varianza_pca": varianza}
# ===== FIN EJERCICIO 5: explore_2d =====

# ===== INICIO EJERCICIO 6: profile_clusters =====
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def profile_clusters(X, labels):
    """Resumimos cada cluster con los datos originales, sin escalar.

    Devuelvo (1) cantidad de clientes y gastos medios por grupo,
    (2) diferencias porcentuales frente al promedio general y
    (3) silueta global, calculada sobre log1p + StandardScaler.
    """
    datos = pd.DataFrame(X).copy()
    if datos.ndim != 2 or datos.shape[1] == 0:
        raise ValueError("X debe tener al menos una variable.")
    if not all(pd.api.types.is_numeric_dtype(datos[c]) for c in datos.columns):
        raise ValueError("Las columnas de gasto deben ser numéricas.")
    valores = datos.to_numpy(dtype=float)
    if not np.isfinite(valores).all() or (valores < 0).any():
        raise ValueError("No admito gastos negativos, vacíos o infinitos.")

    etiquetas = np.asarray(labels)
    if etiquetas.ndim != 1 or len(etiquetas) != len(datos):
        raise ValueError("Debe haber una etiqueta por cada cliente.")
    k = len(np.unique(etiquetas))
    if not 2 <= k < len(datos):
        raise ValueError("La silueta necesita entre 2 y n-1 grupos.")

    # Los promedios deben conservar sus unidades originales.
    agrupados = datos.assign(cluster=etiquetas).groupby("cluster", sort=True)
    conteos = agrupados.size().rename("Clientes")
    promedios = agrupados[datos.columns.tolist()].mean()
    tabla_perfiles = pd.concat([conteos, promedios], axis=1)
    tabla_perfiles.index.name = "Cluster"

    # Comparo con el promedio general, usando porcentajes fáciles de interpretar.
    referencia = datos.mean().replace(0, np.nan)
    diferencias = (promedios.divide(referencia) - 1) * 100
    diferencias.index.name = "Cluster"

    # Es la MISMA transformación usada para crear los clusters con K-means.
    datos_modelo = StandardScaler().fit_transform(np.log1p(datos))
    silueta = float(silhouette_score(datos_modelo, etiquetas))
    return tabla_perfiles, diferencias, silueta
# ===== FIN EJERCICIO 6: profile_clusters =====

# ===== INICIO EJERCICIO 7: explain_model =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import is_classifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer


def explain_model(model, X_test, y_test, n_repeats=10, top=15, random_state=42):
    """Explico un modelo ya entrenado con la importancia por permutación.

    Para cada variable, desordeno sus valores en el conjunto de test y mido
    cuánto empeora el modelo: cuanto más empeora, más depende de esa variable.
    Funciona con cualquier modelo o Pipeline; si le paso un DataFrame crudo y el
    Pipeline tiene un ColumnTransformer, la importancia queda por variable
    original (no por cada columna del one-hot).

    Uso AUC para clasificación binaria, accuracy para más clases y R² para
    regresión. Grafico las `top` variables más importantes y devuelvo un
    diccionario con la tabla completa, la métrica usada y su valor en test.
    Versión inicial hecha para el Ejercicio 10: quien desarrolle el Ejercicio 7
    puede ampliarla (por ejemplo, con SHAP).
    """
    if is_classifier(model):
        metrica = "roc_auc" if len(np.unique(y_test)) == 2 else "accuracy"
    else:
        metrica = "r2"

    nombres = (list(X_test.columns) if hasattr(X_test, "columns")
               else [f"x{i}" for i in range(np.asarray(X_test).shape[1])])

    resultado = permutation_importance(model, X_test, y_test, scoring=metrica,
                                       n_repeats=n_repeats,
                                       random_state=random_state, n_jobs=1)
    tabla = (pd.DataFrame({"variable": nombres,
                           "importancia_media": resultado.importances_mean,
                           "desvio": resultado.importances_std})
             .sort_values("importancia_media", ascending=False)
             .reset_index(drop=True))

    # Valor de la métrica sin desordenar nada: es el punto de partida.
    valor_test = float(get_scorer(metrica)(model, X_test, y_test))

    principales = tabla.head(top).iloc[::-1]   # invierto para que la más importante quede arriba
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(principales))))
    ax.barh(principales["variable"], principales["importancia_media"],
            xerr=principales["desvio"], color="tab:blue", alpha=0.8)
    ax.set_xlabel(f"Caída de {metrica} al desordenar la variable")
    ax.set_title(f"Importancia por permutación ({metrica} en test = {valor_test:.3f})")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()

    return {"importancias": tabla, "metrica": metrica, "valor_test": valor_test}
# ===== FIN EJERCICIO 7: explain_model =====

# ===== INICIO EJERCICIO 10: preprocesamiento y comparación de modelos =====
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone, is_classifier
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (KFold, RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR


def resumen_variables(X):
    """Resumo cada variable para el análisis exploratorio del Ejercicio 10.

    Devuelvo un DataFrame con una fila por variable: el tipo (numérica o
    categórica), el porcentaje de valores faltantes y la cantidad de valores
    distintos, ordenado de mayor a menor porcentaje de faltantes.
    """
    datos = pd.DataFrame(X)
    numericas = datos.select_dtypes(include="number").columns
    return (pd.DataFrame({
                "tipo": ["numérica" if c in numericas else "categórica" for c in datos.columns],
                "faltantes_%": (datos.isna().mean() * 100).round(2).to_numpy(),
                "valores_distintos": datos.nunique().to_numpy(),
            }, index=datos.columns)
            .sort_values("faltantes_%", ascending=False))


def crear_preprocesador(X):
    """Armo el ColumnTransformer de la guía a partir de las columnas de X.

    Detecto solo qué columnas son numéricas y cuáles categóricas (texto,
    categoría o booleano). Numéricas: imputo con la mediana y estandarizo.
    Categóricas: imputo con la categoría más frecuente y aplico one-hot
    (ignorando categorías que aparezcan recién en validación). Devuelvo el
    ColumnTransformer sin ajustar, para ponerlo como primer paso de un Pipeline.
    """
    datos = pd.DataFrame(X)
    columnas_numericas = datos.select_dtypes(include="number").columns.tolist()
    columnas_categoricas = [c for c in datos.columns if c not in columnas_numericas]

    numericas = Pipeline([("imputar", SimpleImputer(strategy="median")),
                          ("escalar", StandardScaler())])
    categoricas = Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),
                            ("codificar", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([
        ("num", numericas, columnas_numericas),
        ("cat", categoricas, columnas_categoricas),
    ])


def crear_modelos(tarea, random_state=42):
    """Devuelvo los 4 modelos de la consigna y el espacio de búsqueda de cada uno.

    tarea es "clasificacion" o "regresion". Devuelvo un diccionario
    {nombre: {"estimador": ..., "espacio": {...}}}. En el espacio, una lista es
    un conjunto de valores posibles y loguniform(a, b) es un rango continuo
    entre a y b muestreado en escala logarítmica (sirve para C, gamma, alpha y
    la tasa de aprendizaje, que se mueven en órdenes de magnitud).
    Los nombres del espacio no llevan prefijo: lo agrega buscar_hiperparametros.
    """
    if tarea not in ("clasificacion", "regresion"):
        raise ValueError('tarea debe ser "clasificacion" o "regresion"')
    clasif = tarea == "clasificacion"

    # SVM con kernel RBF: C controla cuánto castigo los errores (margen blando)
    # y gamma cuán curva es la frontera (lo visto en el Ej. 3). En regresión se
    # suma epsilon, el ancho del tubo dentro del cual no cuento error.
    espacio_svm = {"C": loguniform(0.1, 100), "gamma": loguniform(1e-4, 1e-1)}
    if not clasif:
        espacio_svm["epsilon"] = [0.01, 0.05, 0.1, 0.2]

    modelos = {
        "SVM": {
            "estimador": (SVC(kernel="rbf", cache_size=1000) if clasif
                          else SVR(kernel="rbf", cache_size=1000)),
            "espacio": espacio_svm,
        },
        # Random Forest: cuántos árboles, qué tan profundos y cuántas variables
        # sortea cada división (lo que le baja la varianza, Ej. 7).
        "Random Forest": {
            "estimador": (RandomForestClassifier(random_state=random_state, n_jobs=1) if clasif
                          else RandomForestRegressor(random_state=random_state, n_jobs=1)),
            "espacio": {"n_estimators": [200, 400],
                        "max_depth": [None, 10, 20],
                        "min_samples_leaf": [1, 2, 5, 10],
                        "max_features": ["sqrt", 0.3, 0.5]},
        },
        # Gradient Boosting: árboles chicos en secuencia, cada uno corrige los
        # residuos del anterior. learning_rate y n_estimators se compensan.
        "Gradient Boosting": {
            "estimador": (GradientBoostingClassifier(random_state=random_state) if clasif
                          else GradientBoostingRegressor(random_state=random_state)),
            "espacio": {"n_estimators": [100, 200, 400],
                        "learning_rate": loguniform(0.01, 0.3),
                        "max_depth": [2, 3, 4, 5],
                        "subsample": [0.7, 0.85, 1.0]},
        },
        # MLP: arquitectura, regularización L2 (alpha) y tasa de aprendizaje.
        # early_stopping separa un 10 % del fold de entrenamiento para cortar
        # cuando la validación deja de mejorar (Ej. 1).
        "MLP": {
            "estimador": (MLPClassifier if clasif else MLPRegressor)(
                max_iter=500, early_stopping=True, random_state=random_state),
            "espacio": {"hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
                        "alpha": loguniform(1e-5, 1),
                        "learning_rate_init": loguniform(1e-4, 1e-2)},
        },
    }
    return modelos


def armar_pipeline(preprocesador, estimador, objetivo_log=False):
    """Encadeno preprocesamiento y modelo en un único Pipeline (Nota 2).

    Clono el preprocesador para que cada modelo tenga el suyo sin ajustar.
    Con objetivo_log=True (regresión con objetivo asimétrico, como un precio)
    envuelvo el Pipeline en un TransformedTargetRegressor: entreno sobre
    log(y) estandarizado y las predicciones vuelven solas a la escala original,
    así RMSE y MAE quedan en dólares.
    """
    pipe = Pipeline([("preproceso", clone(preprocesador)),
                     ("modelo", clone(estimador))])
    if not objetivo_log:
        return pipe
    transformacion_y = Pipeline([
        ("log", FunctionTransformer(np.log, inverse_func=np.exp, check_inverse=False)),
        ("escalar", StandardScaler()),
    ])
    return TransformedTargetRegressor(regressor=pipe, transformer=transformacion_y)


def buscar_hiperparametros(modelo, espacio, X, y, scoring, n_iter=15, cv=3,
                           random_state=42, n_jobs=-1):
    """Busco hiperparámetros con RandomizedSearchCV y devuelvo la búsqueda ajustada.

    modelo es el armado con armar_pipeline. Le agrego a cada nombre del espacio
    el prefijo del paso "modelo" (y "regressor__" si el objetivo está
    transformado). Los folds son estratificados en clasificación. Como el
    preprocesamiento está dentro del Pipeline, se reajusta en cada fold.
    """
    prefijo = "modelo__"
    if isinstance(modelo, TransformedTargetRegressor):
        prefijo = "regressor__" + prefijo
    espacio_con_prefijo = {prefijo + nombre: valores for nombre, valores in espacio.items()}

    if is_classifier(modelo):
        folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    else:
        folds = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    busqueda = RandomizedSearchCV(modelo, espacio_con_prefijo, n_iter=n_iter,
                                  scoring=scoring, cv=folds,
                                  random_state=random_state, n_jobs=n_jobs)
    busqueda.fit(X, y)
    return busqueda


def comparar_modelos(X, y, preprocesador, modelos, scoring, n_iter=15, cv_busqueda=3,
                     k=5, objetivo_log=False, muestra_busqueda=None, n_jobs=-1,
                     random_state=42, verbose=True):
    """Corro búsqueda + validación para cada modelo y armo la tabla comparativa.

    Para cada modelo: (1) busco hiperparámetros con buscar_hiperparametros,
    (2) evalúo la mejor configuración con evaluate_model (k folds, media y
    desvío) y (3) guardo los mejores parámetros y los tiempos.
    Con muestra_busqueda=n hago la búsqueda sobre una muestra de n filas
    (estratificada en clasificación) y la evaluación con todas las filas de X:
    sirve cuando el dataset es grande y la búsqueda tarda mucho (Adult).
    Ojo: evaluate_model usa datos que participaron de la búsqueda, así que el
    resultado puede ser algo optimista; por eso en los notebooks reservo además
    un conjunto de test que no toco hasta el final.

    Devuelvo (tabla, detalle). tabla tiene una fila por modelo y columnas
    "<métrica>_media" y "<métrica>_desvio"; detalle guarda por modelo la
    búsqueda ajustada, la tabla de evaluate_model y los mejores parámetros.
    """
    X_busq, y_busq = X, y
    if muestra_busqueda is not None and muestra_busqueda < len(X):
        estratos = y if is_classifier(next(iter(modelos.values()))["estimador"]) else None
        X_busq, _, y_busq, _ = train_test_split(X, y, train_size=muestra_busqueda,
                                                stratify=estratos,
                                                random_state=random_state)
        if verbose:
            print(f"Búsqueda sobre una muestra de {len(X_busq)} filas; "
                  f"evaluación con las {len(X)} filas.")

    filas, detalle = [], {}
    for nombre, config in modelos.items():
        inicio = time.time()
        modelo = armar_pipeline(preprocesador, config["estimador"], objetivo_log)
        busqueda = buscar_hiperparametros(modelo, config["espacio"], X_busq, y_busq, scoring,
                                          n_iter=n_iter, cv=cv_busqueda,
                                          random_state=random_state, n_jobs=n_jobs)
        t_busqueda = time.time() - inicio

        # evaluate_model recibe la mejor configuración SIN entrenar (clone):
        # la vuelve a ajustar dentro de cada uno de sus k folds.
        inicio = time.time()
        evaluacion = evaluate_model(clone(busqueda.best_estimator_), X, y, k=k,
                                    n_jobs=n_jobs, random_state=random_state)
        t_eval = time.time() - inicio

        fila = {"modelo": nombre}
        for _, m in evaluacion.iterrows():
            fila[f"{m['metrica']}_media"] = m["media"]
            fila[f"{m['metrica']}_desvio"] = m["desvio_estandar"]
        fila["tiempo_busqueda_s"] = round(t_busqueda, 1)
        fila["tiempo_evaluacion_s"] = round(t_eval, 1)
        filas.append(fila)

        # Guardo los parámetros sin el prefijo, que es más fácil de leer.
        mejores = {p.split("__")[-1]: v for p, v in busqueda.best_params_.items()}
        detalle[nombre] = {"busqueda": busqueda, "evaluacion": evaluacion,
                           "mejores_parametros": mejores}
        if verbose:
            print(f"{nombre}: búsqueda {t_busqueda:.0f} s, evaluación {t_eval:.0f} s, "
                  f"mejor {scoring} en la búsqueda = {busqueda.best_score_:.4f}")
    return pd.DataFrame(filas).set_index("modelo"), detalle

def evaluar_en_test(modelo, X_train, y_train, X_test, y_test):
    """Entreno un modelo con todo el entrenamiento y lo mido una sola vez en test.

    Uso las mismas métricas que evaluate_model, para poder poner los números
    lado a lado: accuracy, F1 y AUC en clasificación binaria (y en 0/1) y
    RMSE, MAE y R² en regresión. Devuelvo (modelo_entrenado, diccionario).
    """
    from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                                 mean_squared_error, r2_score, roc_auc_score)
    modelo = clone(modelo).fit(X_train, y_train)
    pred = modelo.predict(X_test)
    if is_classifier(modelo):
        # Para el AUC necesito un puntaje continuo, no la clase predicha.
        puntaje = (modelo.decision_function(X_test) if hasattr(modelo, "decision_function")
                   else modelo.predict_proba(X_test)[:, 1])
        return modelo, {"accuracy": accuracy_score(y_test, pred),
                        "F1": f1_score(y_test, pred),
                        "AUC": roc_auc_score(y_test, puntaje)}
    return modelo, {"RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
                    "MAE": mean_absolute_error(y_test, pred),
                    "R2": r2_score(y_test, pred)}
# ===== FIN EJERCICIO 10: preprocesamiento y comparación de modelos =====
