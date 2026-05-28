"""
hyperparameter_tuning.py
------------------------
Funciones para optimización de hiperparámetros.
Usa GridSearchCV y RandomizedSearchCV.
Proyecto Urban Move — SCY1101
"""

import os
import joblib
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models', 'trained_models')


def optimizar_arbol_grid(X_train, y_train):
    """Optimiza DecisionTreeRegressor con GridSearchCV.
    Prueba todas las combinaciones del grid.
    
    Parámetros:
        X_train, y_train: datos de entrenamiento
    
    Retorna:
        mejor modelo entrenado
    """
    param_grid = {
        'max_depth':         [3, 5, 10, None],
        'min_samples_split': [2, 5, 10],
        'criterion':         ['squared_error', 'friedman_mse']
    }

    grid_search = GridSearchCV(
        estimator=DecisionTreeRegressor(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring='r2'
    )
    grid_search.fit(X_train, y_train)

    print(f"Mejor combinación: {grid_search.best_params_}")
    print(f"Mejor R2 (CV): {grid_search.best_score_ * 100:.2f}%")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(grid_search.best_estimator_,
                os.path.join(MODELS_DIR, 'decision_tree_optimizado.pkl'))
    print("Guardado: decision_tree_optimizado.pkl")

    return grid_search.best_estimator_


def optimizar_forest_random(X_train, y_train, n_iter=30):
    """Optimiza RandomForestRegressor con RandomizedSearchCV.
    Más eficiente que GridSearch para espacios grandes.
    
    Parámetros:
        X_train, y_train: datos de entrenamiento
        n_iter (int): número de combinaciones a probar
    
    Retorna:
        mejor modelo entrenado
    """
    param_dist = {
        'n_estimators':      [50, 100, 150, 200, 300],
        'max_depth':         [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf':  [1, 2, 4],
        'max_features':      ['sqrt', 'log2'],
    }

    rand_search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=5,
        scoring='r2',
        random_state=42
    )
    rand_search.fit(X_train, y_train)

    print(f"Mejor combinación: {rand_search.best_params_}")
    print(f"Mejor R2 (CV): {rand_search.best_score_ * 100:.2f}%")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(rand_search.best_estimator_,
                os.path.join(MODELS_DIR, 'random_forest_optimizado.pkl'))
    print("Guardado: random_forest_optimizado.pkl")

    return rand_search.best_estimator_
