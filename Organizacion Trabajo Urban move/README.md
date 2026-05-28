# Urban Move — Proyecto Machine Learning
**Asignatura:** SCY1101 · Programación para la Ciencia de Datos  
**Dataset:** Micro-movilidad (Scooters Eléctricos) — 1200 viajes, 12 variables  
**Objetivo:** Predecir la duración del viaje (`target_duracion_min`) y segmentar perfiles de usuario.

---

## Estructura del proyecto

```
Organizacion Trabajo Urban move/
├── data/
│   └── 6_urban_move.csv              # Dataset original
├── Notebooks/
│   ├── AnalisisExploratorio.ipynb    # EDA completo
│   ├── 02_supervised_modeling.ipynb  # Modelos supervisados
│   ├── 03_model_evaluation.ipynb     # Evaluación + validación cruzada
│   ├── 04_hyperparameter_optimization.ipynb  # GridSearchCV + RandomizedSearchCV
│   ├── Modelos_No_Supervisados.ipynb # K-Means + DBSCAN + PCA
│   └── 05_final_analysis.ipynb       # Integración y conclusiones
├── src/
│   ├── preprocesamiento.py           # Limpieza, codificación, escalado
│   ├── entrenamiento.py              # LinearRegression, DecisionTree, RandomForest
│   ├── evaluacion.py                 # R², MAE, RMSE, validación cruzada, gráficos
│   └── optimizacion.py               # GridSearchCV, RandomizedSearchCV
├── models/
│   └── trained_models/               # Modelos serializados (.pkl)
├── result/
│   ├── metrics/                      # CSV y JSON con métricas
│   ├── plots/                        # Gráficos generados
│   └── reports/                      # Reportes textuales
└── docs/                             # Informe PDF (12-15 páginas)
```

---

## Cómo ejecutar

### Requisitos
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Orden de ejecución de notebooks
1. `AnalisisExploratorio.ipynb` — Entender el dataset
2. `02_supervised_modeling.ipynb` — Entrenar modelos supervisados
3. `03_model_evaluation.ipynb` — Evaluar con validación cruzada
4. `04_hyperparameter_optimization.ipynb` — Optimizar hiperparámetros
5. `Modelos_No_Supervisados.ipynb` — Clustering y PCA
6. `05_final_analysis.ipynb` — Análisis e integración final

### Ejecutar pipeline completo desde Python
```python
import sys
sys.path.insert(0, 'src')

from preprocesamiento import pipeline_completo
from entrenamiento    import entrenar_todos
from evaluacion       import comparar_modelos

X_train, X_test, y_train, y_test, scaler, encoders = pipeline_completo('data/6_urban_move.csv')
modelos = entrenar_todos(X_train, y_train)
df_metricas = comparar_modelos(modelos, X_test, y_test)
```

---

## Modelos implementados

### Supervisados (Regresión)
| Modelo | Descripción |
|---|---|
| LinearRegression | Baseline lineal |
| DecisionTreeRegressor | Árbol interpretable |
| RandomForestRegressor | Ensamble, mejor rendimiento |

### No Supervisados (Clustering)
| Técnica | Descripción |
|---|---|
| K-Means (k=3) | 3 perfiles de usuario |
| DBSCAN | Detección de outliers |
| PCA | Reducción de dimensionalidad (visualización) |

### Optimización
| Técnica | Modelo objetivo |
|---|---|
| GridSearchCV | DecisionTreeRegressor |
| RandomizedSearchCV | RandomForestRegressor |

---

## Notas de reproducibilidad
- `random_state=42` en todos los modelos y splits.
- El scaler se ajusta solo con datos de entrenamiento (sin data leakage).
- Todos los modelos entrenados se guardan en `models/trained_models/`.
