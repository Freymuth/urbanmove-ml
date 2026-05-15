from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

def entrenar_modelo_arbol(df):
    
    X = df.drop('target_duracion_min', axis=1)
    y = df['target_duracion_min']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    
    modelo = DecisionTreeRegressor(max_depth=5, random_state=42)
    modelo.fit(X_train, y_train)
    
    return modelo, X_test, y_test