# =====================================================
# EJEMPLO 1: Predicción de NIVEL DE HIDRATACIÓN a partir de INGESTA DE AGUA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
# Cepeda Darrell NC 0030    Fecha 27/11/2026
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 personas)
# Ingesta diaria de agua en litros (entre 0.5 y 3.5 litros)
np.random.seed(42)  # Para que los resultados sean siempre iguales
agua_litros = np.random.uniform(0.5, 3.5, 20)

# Nivel de hidratación (%) generado con una fórmula + ruido realista
# Fórmula base: hidratación ≈ 45 + 15*(agua - 0.5) (rango aproximado entre 45% y 95%)
hidratacion = 45 + 15 * (agua_litros - 0.5) + np.random.normal(0, 3, 20)
hidratacion = np.clip(hidratacion, 0, 100)  # Limitar entre 0% y 100%

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Agua_Litros': agua_litros,
    'Nivel_Hidratacion': hidratacion
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (litros de agua), y = salida (nivel de hidratación %)
X = datos[['Agua_Litros']]        # debe ser matriz (con doble corchete)
y = datos['Nivel_Hidratacion']    # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Hidratación = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Agua_Litros")

# 7️⃣ PREDECIR UN CASO NUEVO
nueva_ingesta = np.array([[2.2]])  # persona que bebe 2.2 litros de agua al día
hidratacion_predicha = modelo.predict(nueva_ingesta)
print(f"\n💧 Para una persona que bebe 2.2 L de agua, el nivel de hidratación predicho es: {hidratacion_predicha[0]:.2f}%")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Agua_Litros'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Agua_Litros'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(0.5, 3.5, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(2.2, hidratacion_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('💧 Predicción de Nivel de Hidratación a partir de Ingesta de Agua Cepeda Darrell 0030', fontsize=13, fontweight='bold')
plt.xlabel('Ingesta diaria de agua (Litros)')
plt.ylabel('Nivel de hidratación (%)')
plt.legend()
plt.tight_layout()
plt.show()

print("Programa ejecutado por Cepeda Darrell NC 0030")