from sklearn.metrics import mean_squared_error, r2_score

def evaluar_modelo(modelo, X_test, y_test):
    predicciones = modelo.predict(X_test)
    r2 = r2_score(y_test, predicciones)
    mse = mean_squared_error(y_test, predicciones)
    
    return r2, mse