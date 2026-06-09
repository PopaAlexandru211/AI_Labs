# Importăm bibliotecile necesare
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ============================================
# Exercițiul 1: Încărcați setul de date diabetes
# ============================================
diabetes = load_diabetes()
print("Setul de date a fost încărcat cu succes!")
print(f"Forma datelor: {diabetes.data.shape}")
print(f"Forma target-ului: {diabetes.target.shape}")

# ============================================
# Exercițiul 2: Afișați primele 5 rânduri într-un DataFrame Pandas
# ============================================
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df['target'] = diabetes.target
print("\nPrimele 5 rânduri din dataset:")
print(df.head())

# ============================================
# Exercițiul 3: Listați toate caracteristicile disponibile (feature_names)
# ============================================
print("\nCaracteristicile disponibile:")
for i, feature in enumerate(diabetes.feature_names):
    print(f"{i+1}. {feature}")

# ============================================
# Exercițiul 4: Cum putem accesa informatii statistice
# ============================================
print("\nInformații statistice pentru toate caracteristicile:")
print(df.describe())

# Putem accesa și statistici individuale:
print(f"\nMedia BMI: {df['bmi'].mean():.3f}")
print(f"Deviația standard BMI: {df['bmi'].std():.3f}")
print(f"Valoarea minimă BMI: {df['bmi'].min():.3f}")
print(f"Valoarea maximă BMI: {df['bmi'].max():.3f}")

# ============================================
# Exercițiul 5: Creați o histogramă pentru caracteristica BMI
# ============================================
plt.figure(figsize=(10, 6))
plt.hist(df['bmi'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
plt.xlabel('BMI (Indicele de Masă Corporală)', fontsize=12)
plt.ylabel('Frecvență', fontsize=12)
plt.title('Histograma pentru caracteristica BMI', fontsize=14)
plt.grid(True, alpha=0.3)
plt.show()

# ============================================
# Exercițiul 6: Grafic pentru BMI și vârstă în funcție de variabila țintă
# ============================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Grafic BMI vs target
ax1.scatter(df['bmi'], df['target'], alpha=0.6, color='blue')
ax1.set_xlabel('BMI', fontsize=12)
ax1.set_ylabel('Progresia diabetului (target)', fontsize=12)
ax1.set_title('BMI vs Progresia Diabetului', fontsize=14)
ax1.grid(True, alpha=0.3)

# Grafic vârstă vs target
ax2.scatter(df['age'], df['target'], alpha=0.6, color='green')
ax2.set_xlabel('Vârsta', fontsize=12)
ax2.set_ylabel('Progresia diabetului (target)', fontsize=12)
ax2.set_title('Vârsta vs Progresia Diabetului', fontsize=14)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================
# Exercițiul 7: Regresie liniară simplă folosind BMI
# ============================================
print("\n" + "="*50)
print("REGRESIE LINIARĂ SIMPLĂ - Folosind BMI")
print("="*50)

# Selectăm doar coloana BMI ca input (X)
X_bmi = df[['bmi']]  # Notă: dublu paranteză pentru a fi DataFrame
y = df['target']

# Împărțim datele în set de antrenare și testare (80%-20%)
X_train, X_test, y_train, y_test = train_test_split(X_bmi, y, test_size=0.2, random_state=42)

print(f"Set de antrenare: {X_train.shape[0]} mostre")
print(f"Set de testare: {X_test.shape[0]} mostre")

# Antrenăm modelul de regresie liniară
model_bmi = LinearRegression()
model_bmi.fit(X_train, y_train)

# Facem predicții pe setul de testare
y_pred_bmi = model_bmi.predict(X_test)

# Afișăm coeficienții modelului
print(f"\nCoeficient (panta - m): {model_bmi.coef_[0]:.3f}")
print(f"Intercept (b): {model_bmi.intercept_:.3f}")
print(f"Ecuația: y = {model_bmi.coef_[0]:.3f} * BMI + {model_bmi.intercept_:.3f}")

# Reprezentăm grafic datele de testare și linia de regresie
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', alpha=0.6, label='Date reale (test)')
plt.plot(X_test, y_pred_bmi, color='red', linewidth=2, label='Linia de regresie')
plt.xlabel('BMI', fontsize=12)
plt.ylabel('Progresia diabetului', fontsize=12)
plt.title('Regresie liniară: BMI vs Progresia Diabetului', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Calculăm eroarea pătratică medie (MSE)
mse_bmi = mean_squared_error(y_test, y_pred_bmi)
rmse_bmi = np.sqrt(mse_bmi)
mae_bmi = mean_absolute_error(y_test, y_pred_bmi)
r2_bmi = r2_score(y_test, y_pred_bmi)

print(f"\nMetrici de evaluare - Model cu BMI:")
print(f"MSE (Mean Squared Error): {mse_bmi:.3f}")
print(f"RMSE (Root Mean Squared Error): {rmse_bmi:.3f}")
print(f"MAE (Mean Absolute Error): {mae_bmi:.3f}")
print(f"R² Score: {r2_bmi:.3f}")

# ============================================
# Exercițiul 8: Regresie pe două caracteristici (BMI și BP)
# ============================================
print("\n" + "="*50)
print("REGRESIE LINIARĂ MULTIPLĂ - Folosind BMI și BP")
print("="*50)

# Selectăm BMI și BP ca input (X)
X_multi = df[['bmi', 'bp']]
y = df['target']

# Împărțim datele
X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
    X_multi, y, test_size=0.2, random_state=42
)

# Antrenăm noul model
model_multi = LinearRegression()
model_multi.fit(X_train_multi, y_train_multi)

# Facem predicții
y_pred_multi = model_multi.predict(X_test_multi)

# Afișăm coeficienții pentru fiecare caracteristică
print("\nCoeficienții modelului:")
print(f"Coeficient pentru BMI: {model_multi.coef_[0]:.3f}")
print(f"Coeficient pentru BP (Blood Pressure): {model_multi.coef_[1]:.3f}")
print(f"Intercept: {model_multi.intercept_:.3f}")
print(f"\nEcuația: y = {model_multi.coef_[0]:.3f} * BMI + {model_multi.coef_[1]:.3f} * BP + {model_multi.intercept_:.3f}")

# Calculăm R² score pe setul de testare
r2_multi = r2_score(y_test_multi, y_pred_multi)
mse_multi = mean_squared_error(y_test_multi, y_pred_multi)

print(f"\nMetrici de evaluare - Model cu BMI și BP:")
print(f"MSE: {mse_multi:.3f}")
print(f"R² Score: {r2_multi:.3f}")

# Comparație între cele două modele
print("\n" + "="*50)
print("COMPARAȚIE ÎNTRE MODELE")
print("="*50)
print(f"Model simplu (doar BMI) - R²: {r2_bmi:.3f}")
print(f"Model multiplu (BMI + BP) - R²: {r2_multi:.3f}")
print(f"Îmbunătățire: {(r2_multi - r2_bmi)*100:.2f}%")

# Vizualizare predicții vs valori reale pentru modelul multiplu
plt.figure(figsize=(10, 6))
plt.scatter(y_test_multi, y_pred_multi, alpha=0.6, color='purple')
plt.plot([y_test_multi.min(), y_test_multi.max()],
         [y_test_multi.min(), y_test_multi.max()],
         'r--', lw=2, label='Predicție perfectă')
plt.xlabel('Valori reale', fontsize=12)
plt.ylabel('Valori prezise', fontsize=12)
plt.title('Model multiplu: Valori prezise vs Valori reale', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()