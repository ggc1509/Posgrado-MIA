# ==============================================================================
# SCRIPT 02: EXTRACCIÓN DE CARACTERÍSTICAS, VALIDACIÓN Y ENTRENAMIENTO (MESA 1)
# Proyecto: Diagnóstico de Fallas en Motor Triaxial (Random Forest)
# Salidas: modelo_motor_rf.pkl + Tablas de Métricas + 4 Gráficas (300 DPI)
# ==============================================================================

import os
import glob
import zipfile
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_curve,
    auc
)

plt.rcParams['font.sans-serif'] = 'Segoe UI'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

RUTA_ZIP = "mesa1.zip"
CARPETA_DATOS = "datasetmesa1_extracted"
CARPETA_SALIDA = "resultados_presentacion/02_entrenamiento_modelo"
os.makedirs(CARPETA_SALIDA, exist_ok=True)

# Extraer ZIP si aún no está extraído
if not os.path.exists(CARPETA_DATOS) and os.path.exists(RUTA_ZIP):
    with zipfile.ZipFile(RUTA_ZIP, "r") as z:
        z.extractall(CARPETA_DATOS)

VENTANA = 200     # 200 muestras (~0.5 s)
PASO = 100        # Solapamiento 50% (100 muestras)


# ==============================================================================
# 1. FUNCIÓN DE EXTRACCIÓN DE CARACTERÍSTICAS (USAR IDÉNTICA EN LA GUI)
# ==============================================================================
def extraer_features_ventana(seg_x, seg_y, seg_z, fs=406.66, ref_dc_y=48.0, ref_dc_z=14.0):
    feats = {}
    freqs = rfftfreq(len(seg_x), d=1.0 / fs)

    for eje, sig in zip(['X', 'Y', 'Z'], [seg_x, seg_y, seg_z]):
        media_dc = np.mean(sig)
        feats[f'dc_{eje}'] = media_dc

        ac = sig - media_dc
        rms = np.sqrt(np.mean(ac ** 2))
        feats[f'rms_{eje}'] = rms
        feats[f'p2p_{eje}'] = np.ptp(ac)
        feats[f'kurt_{eje}'] = kurtosis(ac) if rms > 1e-6 else 0.0

        espectro = np.abs(rfft(ac))
        idx_dom = np.argmax(espectro[1:]) + 1
        fdom = freqs[idx_dom]
        feats[f'fdom_{eje}'] = fdom

        # Energía en altas frecuencias (> 45 Hz)
        mask_alta = freqs > 45.0
        feats[f'e_alta_{eje}'] = np.sum(espectro[mask_alta] ** 2) / len(ac)

        # Centroide espectral y razón RMS/Frecuencia (compensación por RPM)
        suma_esp = np.sum(espectro[1:])
        cent = np.sum(freqs[1:] * espectro[1:]) / suma_esp if suma_esp > 1e-6 else 0.0
        feats[f'cent_{eje}'] = cent
        feats[f'rms_fdom_{eje}'] = rms / (fdom + 1.0)

    # Magnitudes globales y desviación angular respecto a la posición horizontal calibrada
    feats['rms_total'] = np.sqrt(feats['rms_X'] ** 2 + feats['rms_Y'] ** 2 + feats['rms_Z'] ** 2)
    feats['dc_norma'] = np.sqrt(feats['dc_X'] ** 2 + feats['dc_Y'] ** 2 + feats['dc_Z'] ** 2)
    feats['desv_dc_Y'] = abs(feats['dc_Y'] - ref_dc_y)
    feats['desv_dc_Z'] = abs(feats['dc_Z'] - ref_dc_z)
    feats['desv_dc_radial'] = np.sqrt(feats['desv_dc_Y'] ** 2 + feats['desv_dc_Z'] ** 2)

    return feats


# ==============================================================================
# 2. CALIBRACIÓN AUTOMÁTICA DE REFERENCIAS DC Y FS DE MESA 1
# ==============================================================================
archivos_csv = sorted(glob.glob(os.path.join(CARPETA_DATOS, "**", "*.csv"), recursive=True))
print(f"Archivos encontrados para entrenamiento: {len(archivos_csv)}")

dc_y_ref_vals, dc_z_ref_vals, fs_vals = [], [], []
datos_cargados = []

for ruta in archivos_csv:
    fname = os.path.basename(ruta)
    nombre_low = fname.lower()
    if nombre_low.startswith("detenido"):
        clase = "detenido"
    elif nombre_low.startswith("normal"):
        clase = "normal"
    elif nombre_low.startswith("inclinado") or nombre_low.startswith("inclinacion"):
        clase = "inclinado"
    elif nombre_low.startswith("sobrecarga"):
        clase = "sobrecarga"
    else:
        continue

    df = pd.read_csv(ruta)
    col_x = 'Eje_X (mg)' if 'Eje_X (mg)' in df.columns else 'Eje_X'
    col_y = 'Eje_Y (mg)' if 'Eje_Y (mg)' in df.columns else 'Eje_Y'
    col_z = 'Eje_Z (mg)' if 'Eje_Z (mg)' in df.columns else 'Eje_Z'

    x = df[col_x].values
    y = df[col_y].values
    z = df[col_z].values

    if 'Timestamp' in df.columns:
        t = pd.to_datetime(df['Timestamp'])
        dur = (t.iloc[-1] - t.iloc[0]).total_seconds()
        if dur > 0:
            fs_vals.append((len(df) - 1) / dur)

    if clase in ["normal", "detenido"]:
        dc_y_ref_vals.append(np.mean(y))
        dc_z_ref_vals.append(np.mean(z))

    datos_cargados.append((fname, clase, x, y, z))

FS = round(float(np.mean(fs_vals)), 2) if fs_vals else 406.66
REF_DC_Y = round(float(np.mean(dc_y_ref_vals)), 2)
REF_DC_Z = round(float(np.mean(dc_z_ref_vals)), 2)

print(f"Calibración Mesa 1 -> Fs = {FS:.2f} Hz | REF_DC_Y = {REF_DC_Y:.2f} mg | REF_DC_Z = {REF_DC_Z:.2f} mg")

# ==============================================================================
# 3. CONSTRUCCIÓN DE LA MATRIZ DE VENTANAS
# ==============================================================================
filas = []
for fname, clase, x, y, z in datos_cargados:
    for inicio in range(0, len(x) - VENTANA + 1, PASO):
        fin = inicio + VENTANA
        f_dict = extraer_features_ventana(
            x[inicio:fin], y[inicio:fin], z[inicio:fin],
            fs=FS, ref_dc_y=REF_DC_Y, ref_dc_z=REF_DC_Z
        )
        f_dict['clase'] = clase
        f_dict['grupo_archivo'] = fname
        filas.append(f_dict)

df_ventanas = pd.DataFrame(filas)
columnas_features = [c for c in df_ventanas.columns if c not in ['clase', 'grupo_archivo']]
print(f"Matriz generada: {df_ventanas.shape[0]} ventanas x {len(columnas_features)} características.")

X = df_ventanas[columnas_features]
y = df_ventanas['clase']
grupos = df_ventanas['grupo_archivo']
clases_ordenadas = ['detenido', 'normal', 'inclinado', 'sobrecarga']

# ==============================================================================
# 4. VALIDACIÓN CRUZADA ESTRICTA POR GRUPO (5-FOLD STRATIFIED GROUP CV)
# ==============================================================================
sgkf = StratifiedGroupKFold(n_splits=5)

resultados_folds = []
y_true_global = []
y_pred_global = []
y_prob_global = np.zeros((len(df_ventanas), len(clases_ordenadas)))

for fold, (idx_train, idx_val) in enumerate(sgkf.split(X, y, grupos), 1):
    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X.iloc[idx_train], y.iloc[idx_train])

    preds = clf.predict(X.iloc[idx_val])
    probs = clf.predict_proba(X.iloc[idx_val])

    # Alinear columnas de probabilidad con clases_ordenadas
    idx_map = [list(clf.classes_).index(c) for c in clases_ordenadas]
    probs_ord = probs[:, idx_map]

    acc = accuracy_score(y.iloc[idx_val], preds)
    f1_mac = f1_score(y.iloc[idx_val], preds, average='macro')

    resultados_folds.append({
        "Fold": f"Pliegue {fold}",
        "Archivos_Val": df_ventanas.iloc[idx_val]['grupo_archivo'].nunique(),
        "Ventanas_Val": len(idx_val),
        "Accuracy_pct": round(acc * 100, 2),
        "F1_Macro_pct": round(f1_mac * 100, 2)
    })

    y_true_global.extend(y.iloc[idx_val])
    y_pred_global.extend(preds)
    y_prob_global[idx_val] = probs_ord

df_folds = pd.DataFrame(resultados_folds)
acc_media = df_folds["Accuracy_pct"].mean()
acc_de = df_folds["Accuracy_pct"].std()
f1_media = df_folds["F1_Macro_pct"].mean()

print("\n=== MÉTRICAS POR PLIEGUE (5-FOLD GROUP CV) ===")
print(df_folds.to_string(index=False))
print(f"\nAccuracy Global: {acc_media:.2f}% ± {acc_de:.2f}% | F1-Macro Global: {f1_media:.2f}%")

# Reporte de clasificación detallado
reporte_dict = classification_report(
    y_true_global, y_pred_global,
    target_names=clases_ordenadas, labels=clases_ordenadas, output_dict=True
)
df_reporte = pd.DataFrame(reporte_dict).transpose().round(4)
df_reporte.to_csv(os.path.join(CARPETA_SALIDA, "tabla_reporte_clasificacion.csv"))
df_folds.to_csv(os.path.join(CARPETA_SALIDA, "tabla_metricas_cv_folds.csv"), index=False)

print("\n=== REPORTE DE CLASIFICACIÓN POR CLASE ===")
print(df_reporte)

# ==============================================================================
# 5. ENTRENAMIENTO DEL MODELO DEFINITIVO (100% DE LOS 50 ARCHIVOS) Y EXPORTACIÓN
# ==============================================================================
modelo_final = RandomForestClassifier(
    n_estimators=250,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
modelo_final.fit(X, y)

paquete_modelo = {
    "modelo": modelo_final,
    "columnas": columnas_features,
    "fs": FS,
    "ventana": VENTANA,
    "clases": list(modelo_final.classes_),
    "ref_dc_y": REF_DC_Y,
    "ref_dc_z": REF_DC_Z
}
joblib.dump(paquete_modelo, "modelo_motor_rf.pkl")
joblib.dump(paquete_modelo, os.path.join(CARPETA_SALIDA, "modelo_motor_rf.pkl"))

# ==============================================================================
# 6. GRÁFICAS DE RESULTADOS PARA LA PRESENTACIÓN FINAL
# ==============================================================================
paleta_clases = {
    "detenido": "#64748B",
    "normal": "#16A34A",
    "inclinado": "#D97706",
    "sobrecarga": "#DC2626"
}

# GRÁFICA 1: Matriz de Confusión (Conteos y Porcentajes)
cm = confusion_matrix(y_true_global, y_pred_global, labels=clases_ordenadas)
cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100

annot_matrix = np.empty_like(cm, dtype=object)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        annot_matrix[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(cm_pct, annot=annot_matrix, fmt="", cmap="Blues", cbar=True,
            xticklabels=[c.capitalize() for c in clases_ordenadas],
            yticklabels=[c.capitalize() for c in clases_ordenadas],
            annot_kws={"size": 10.5, "weight": "bold"}, ax=ax)

ax.set_title(f"Matriz de Confusión Global — 5-Fold Group CV (Mesa 1)\n(Exactitud Global: {acc_media:.2f}% ± {acc_de:.2f}%)",
             fontsize=12.5, fontweight="bold", color="#0A285F", pad=12)
ax.set_xlabel("Predicción del Modelo", fontsize=11, fontweight="bold")
ax.set_ylabel("Clase Real", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "01_matriz_confusion_4clases.png"), dpi=300)
plt.close()

# GRÁFICA 2: Curvas ROC Multiclase (One-vs-Rest)
y_bin = label_binarize(y_true_global, classes=clases_ordenadas)
fig, ax = plt.subplots(figsize=(7.8, 5.8))

for i, clase in enumerate(clases_ordenadas):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob_global[:, i])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2.2, color=paleta_clases[clase],
            label=f"{clase.capitalize()} (AUC = {roc_auc:.4f})")

ax.plot([0, 1], [0, 1], color="#94A3B8", lw=1.2, linestyle="--", label="Clasificador Aleatorio (AUC = 0.50)")
ax.set_xlim([-0.01, 1.0])
ax.set_ylim([0.0, 1.02])
ax.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)", fontsize=11, fontweight="bold")
ax.set_ylabel("Tasa de Verdaderos Positivos (Sensibilidad)", fontsize=11, fontweight="bold")
ax.set_title("Curvas ROC Multiclase (Validación Cruzada por Archivo — Mesa 1)", fontsize=12.5, fontweight="bold", color="#0A285F", pad=12)
ax.legend(loc="lower right", frameon=True, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "02_curvas_roc_multiclase.png"), dpi=300)
plt.close()

# GRÁFICA 3: Top 15 Características Más Importantes del Random Forest
importancias = pd.Series(modelo_final.feature_importances_, index=columnas_features).sort_values(ascending=False)
top15 = importancias.head(15)

fig, ax = plt.subplots(figsize=(8.5, 5.5))
sns.barplot(x=top15.values * 100, y=top15.index, hue=top15.index, palette="crest", legend=False, ax=ax)
ax.set_title("Top 15 Variables Físicas Más Discriminativas (Random Forest — Mesa 1)", fontsize=12.5, fontweight="bold", color="#0A285F", pad=12)
ax.set_xlabel("Importancia Relativa (%)", fontsize=11, fontweight="bold")
ax.set_ylabel("Característica Extraída", fontsize=11, fontweight="bold")

for i, val in enumerate(top15.values * 100):
    ax.text(val + 0.15, i, f"{val:.2f}%", va="center", fontsize=9, fontweight="bold", color="#1E293B")

ax.set_xlim(0, max(top15.values * 100) * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "03_importancia_variables_rf.png"), dpi=300)
plt.close()

# GRÁFICA 4: Estabilidad por Pliegue (Accuracy vs F1-Macro en 5-Fold Group CV)
fig, ax = plt.subplots(figsize=(8, 4.8))
x_pos = np.arange(len(df_folds))
width = 0.35

rects1 = ax.bar(x_pos - width / 2, df_folds["Accuracy_pct"], width, label="Accuracy (%)", color="#1E3A8A")
rects2 = ax.bar(x_pos + width / 2, df_folds["F1_Macro_pct"], width, label="F1-Score Macro (%)", color="#0EA5E9")

ax.axhline(acc_media, color="#DC2626", linestyle="--", lw=1.3, label=f"Promedio Accuracy ({acc_media:.2f}%)")
ax.set_ylabel("Porcentaje (%)", fontsize=11, fontweight="bold")
ax.set_title("Desempeño por Pliegue en Validación Cruzada por Archivo (StratifiedGroupKFold)", fontsize=12, fontweight="bold", color="#0A285F", pad=12)
ax.set_xticks(x_pos)
ax.set_xticklabels(df_folds["Fold"], fontsize=10, fontweight="bold")
ax.set_ylim(0, 112)
ax.legend(loc="lower right", frameon=True)

for rect in rects1:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2., h + 1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for rect in rects2:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2., h + 1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "04_estabilidad_folds_cv.png"), dpi=300)
plt.close()

print(f"\n[OK] Modelo guardado como 'modelo_motor_rf.pkl' (con ref_dc_y={REF_DC_Y}, ref_dc_z={REF_DC_Z}).")
print(f"[OK] Tablas y 4 gráficas guardadas en: '{CARPETA_SALIDA}/'")