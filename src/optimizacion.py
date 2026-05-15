from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

def optimizar_hiperparametros(X_train, y_train):
    param_grid = {
        'max_depth': [3, 5, 10],
        'min_samples_split': [2, 5]
    }
    grid = GridSearchCV(DecisionTreeRegressor(), param_grid, cv=5)
    grid.fit(X_train, y_train)
    return grid.best_estimator_