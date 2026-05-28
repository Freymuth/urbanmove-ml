"""
model_training.py
-----------------
Definición y entrenamiento de modelos supervisados.
Proyecto Urban Move — SCY1101
"""

import os
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models', 'trained_models')


def entrenar_modelo_arbol(df, target='target_duracion_min'):
    """Entrena un Árbol de Decisión y lo guarda en disco.
    
    Parámetros:
        df (DataFrame): dataset preprocesado
        target (str): columna objetivo
    
    Retorna:
        modelo, X_test, y_test
    """
    from sklearn.model_selection import train_test_split

    X = df.drop(target, axis=1)
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    modelo = DecisionTreeRegressor(max_depth=5, random_state=42)
    modelo.fit(X_train, y_train)
    print("Árbol de Decisión entrenado")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(modelo, os.path.join(MODELS_DIR, 'decision_tree.pkl'))
    print("Guardado: decision_tree.pkl")

    return modelo, X_test, y_test


def entrenar_regresion_lineal(X_train, y_train):
    """Entrena una Regresión Lineal y la guarda en disco.
    
    Parámetros:
        X_train, y_train: datos de entrenamiento
    
    Retorna:
        modelo entrenado
    """
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    print("Regresión Lineal entrenada")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(modelo, os.path.join(MODELS_DIR, 'linear_regression.pkl'))
    print("Guardado: linear_regression.pkl")

    return modelo


def entrenar_random_forest(X_train, y_train):
    """Entrena un Random Forest y lo guarda en disco.
    
    Parámetros:
        X_train, y_train: datos de entrenamiento
    
    Retorna:
        modelo entrenado
    """
    modelo = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    modelo.fit(X_train, y_train)
    print("Random Forest entrenado")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(modelo, os.path.join(MODELS_DIR, 'random_forest.pkl'))
    print("Guardado: random_forest.pkl")

    return modelo
