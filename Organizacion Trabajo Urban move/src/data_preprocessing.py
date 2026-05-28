"""
data_preprocessing.py
---------------------
Funciones de limpieza, transformación y preparación de datos.
Proyecto Urban Move — SCY1101
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


def procesar_datos(ruta_csv):
    """Carga y preprocesa el dataset Urban Move.
    
    Parámetros:
        ruta_csv (str): ruta al archivo CSV
    
    Retorna:
        df (DataFrame): dataset limpio y codificado
    """
    df = pd.read_csv(ruta_csv)
    print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    
    # Eliminar duplicados
    df = df.drop_duplicates()
    
    # Codificar variable categórica
    le = LabelEncoder()
    df['metodo_desbloqueo'] = le.fit_transform(df['metodo_desbloqueo'])
    
    print("Preprocesamiento completado")
    return df


def dividir_datos(df, target='target_duracion_min', test_size=0.2):
    """Divide el dataset en entrenamiento y prueba.
    
    Parámetros:
        df (DataFrame): dataset preprocesado
        target (str): nombre de la columna objetivo
        test_size (float): proporción de datos para prueba
    
    Retorna:
        X_train, X_test, y_train, y_test
    """
    X = df.drop(target, axis=1)
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    print(f"Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}")
    return X_train, X_test, y_train, y_test
