"""
model_evaluation.py
-------------------
Funciones de evaluación y comparación de modelos.
Proyecto Urban Move — SCY1101
"""

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score


def evaluar_modelo(modelo, X_test, y_test):
    """Calcula R² y MSE de un modelo entrenado.
    
    Parámetros:
        modelo: modelo sklearn entrenado
        X_test: features de prueba
        y_test: valores reales
    
    Retorna:
        r2 (float), mse (float)
    """
    predicciones = modelo.predict(X_test)
    r2  = r2_score(y_test, predicciones)
    mse = mean_squared_error(y_test, predicciones)
    mae = mean_absolute_error(y_test, predicciones)
    rmse = np.sqrt(mse)

    print(f"R2:   {r2 * 100:.2f}%")
    print(f"MAE:  {mae:.2f} min")
    print(f"RMSE: {rmse:.2f} min")
    print(f"MSE:  {mse:.2f}")

    return r2, mse


def validacion_cruzada(modelo, X, y, cv=5):
    """Realiza validación cruzada y reporta R² promedio.
    
    Parámetros:
        modelo: modelo sklearn
        X: features completas
        y: variable objetivo completa
        cv (int): número de folds
    
    Retorna:
        media (float), std (float)
    """
    scores = cross_val_score(modelo, X, y, cv=cv, scoring='r2')
    media = scores.mean()
    std   = scores.std()
    print(f"Validación Cruzada {cv}-fold:")
    print(f"  R² por fold: {[round(s,4) for s in scores]}")
    print(f"  Media: {media*100:.2f}% ± {std*100:.2f}%")
    return media, std
