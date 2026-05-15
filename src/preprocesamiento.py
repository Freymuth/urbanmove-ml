import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def procesar_datos(ruta_csv):
    df = pd.read_csv(ruta_csv)
    
    df = df.drop_duplicates()
    
    le = LabelEncoder()
    if 'metodo_desbloqueo' in df.columns:
        df['metodo_desbloqueo'] = le.fit_transform(df['metodo_desbloqueo'])
    return df