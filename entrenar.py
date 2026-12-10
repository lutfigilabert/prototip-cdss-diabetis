import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Dades d'exemple: [Glucosa (mg/dL), Pressió arterial, IMC, Edat]
X = np.array([
    [85, 66, 26.6, 31],
    [183, 64, 23.3, 32],
    [89, 66, 28.1, 21],
    [137, 40, 43.1, 33],
    [116, 74, 25.6, 30],
    [197, 70, 30.5, 53],
])
# Classes: 0 = Negatiu, 1 = Positiu
y = np.array([0, 1, 0, 1, 0, 1])

# Entrenar model de classificació
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X, y)

# Guardar el model
joblib.dump(modelo, "modelo_diabetes.pkl")
print("Model de classificació guardat correctament.")