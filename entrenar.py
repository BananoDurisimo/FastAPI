import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

#1. DATOS DE ENTRENAMIENTO
# Importante: el nombre de la columna ("clientes") debe ser el mismo que usa main.py

datos = {
    "clientes": [2, 4, 6, 8, 10],
    "ventas": [100000, 150000, 200000, 250000, 300000]
}

df = pd.DataFrame(datos)
print(df)

#2. IDENTIFICACION DE VARIABLES
x = df[["clientes"]]  # Dato de entrada
y = df["ventas"]      # Variable a predecir

#3. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(x, y)

print("Pendiente:", modelo.coef_[0])
print("Intercepto:", modelo.intercept_)
print("R2:", r2_score(y, modelo.predict(x)))
print("MAE:", mean_absolute_error(y, modelo.predict(x)))

#4. PREDICCION DE PRUEBA
nuevo_dato = pd.DataFrame({"clientes": [12]})
prediccion = modelo.predict(nuevo_dato)
print("Ventas estimadas:", prediccion[0])

#5. GUARDAR EL MODELO ENTRENADO (antes de la grafica, para no depender de cerrar la ventana)
joblib.dump(modelo, "modelo_ventas.pkl")
print("\nModelo guardado como modelo_ventas.pkl")

#6. GRAFICA
plt.scatter(x["clientes"], y, label="Ventas reales")
plt.plot(x["clientes"], modelo.predict(x), color="red", label="Línea de regresión")
plt.xlabel("Cantidad de clientes")
plt.ylabel("Ventas")
plt.title("Regresión lineal de ventas")
plt.legend()
plt.grid()
plt.show()
