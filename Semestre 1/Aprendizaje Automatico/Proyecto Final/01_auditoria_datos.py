# ==============================================================================
# SCRIPT 01: EVALUACIÓN Y ANÁLISIS EXPLORATORIO DE DATOS (DATASET 50 ARCHIVOS)
# Proyecto: Diagnóstico de Fallas en Motor Triaxial (LIS3DH @ ~407 Hz)
# Clases: detenido, normal, inclinado, sobrecarga
# ==============================================================================

import os
import glob
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import rfft, rfftfreq

# Configuración estética para gráficas de presentación (300 DPI)
plt.rcParams['font.sans-serif'] = 'Segoe UI'
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
plt.rcParams['axes.linewidth'] = 0.8
sns.set_style("whitegrid")

# Rutas de entrada y salida
RUTA_ZIP = "datasetmotor_50.zip"
CARPETA_DATOS = "datasetmotor_50_extracted"
CARPETA_SALIDA = "resultados_presentacion/01_evaluacion_datos"
os.makedirs(CARPETA_SALIDA, exist_ok=True)

# 1. Extraer ZIP si aún no está extraído
if not os.path.exists(CARPETA_DATOS) and os.path.exists(RUTA_ZIP):
    with zipfile.ZipFile(RUTA_ZIP, "r") as z:
        z.extractall(CARPETA_DATOS)

archivos_csv = sorted(glob.glob(os.path.join(CARPETA_DATOS, "**", "*.csv"), recursive=True))
print(f"Total de archivos CSV encontrados: {len(archivos_csv)}")

def obtener_etiquetas(nombre_archivo):
    nombre = nombre_archivo.lower()
    if nombre.startswith("detenido"):
        clase = "detenido"
    elif nombre.startswith("normal"):
        clase = "normal"
    elif nombre.startswith("inclinacion"):
        clase = "inclinado"
    elif nombre.startswith("sobrecarga"):
        clase = "sobrecarga"
    else:
        clase = "desconocida"

    if "baja" in nombre:
        velocidad = "Baja"
    elif "media" in nombre:
        velocidad = "Media"
    elif "alta" in nombre:
        velocidad = "Alta"
    else:
        velocidad = "Estático (0 RPM)"
    return clase, velocidad

# 2. Auditoría archivo por archivo y extracción de métricas físicas globales
registros_auditoria = []
senales_ejemplo = {}

for ruta in archivos_csv:
    fname = os.path.basename(ruta)
    clase, velocidad = obtener_etiquetas(fname)
    df = pd.read_csv(ruta)

    t = pd.to_datetime(df['Timestamp'])
    duracion_s = (t.iloc[-1] - t.iloc[0]).total_seconds()
    fs_real = (len(df) - 1) / duracion_s

    x = df['Eje_X (mg)'].values
    y = df['Eje_Y (mg)'].values
    z = df['Eje_Z (mg)'].values

    dc_x, dc_y, dc_z = np.mean(x), np.mean(y), np.mean(z)
    rms_x = np.sqrt(np.mean((x - dc_x)**2))
    rms_y = np.sqrt(np.mean((y - dc_y)**2))
    rms_z = np.sqrt(np.mean((z - dc_z)**2))
    rms_total = np.sqrt(rms_x**2 + rms_y**2 + rms_z**2)

    registros_auditoria.append({
        "Archivo": fname,
        "Clase": clase,
        "Velocidad": velocidad,
        "Muestras": len(df),
        "Nulos": int(df.isna().sum().sum()),
        "Duracion_s": round(duracion_s, 2),
        "Fs_Hz": round(fs_real, 2),
        "DC_X_mg": round(dc_x, 2),
        "DC_Y_mg": round(dc_y, 2),
        "DC_Z_mg": round(dc_z, 2),
        "RMS_Total_mg": round(rms_total, 2)
    })

    # Guardar una réplica de muestra por clase (velocidad media) para graficar ondas
    if clase not in senales_ejemplo and ("media" in fname or clase == "detenido"):
        senales_ejemplo[clase] = (x[:400], y[:400], z[:400], fname)

df_auditoria = pd.DataFrame(registros_auditoria)
df_auditoria.to_csv(os.path.join(CARPETA_SALIDA, "tabla_auditoria_50_archivos.csv"), index=False)

# 3. Tabla Resumen por Clase y Régimen de Velocidad
resumen_clase = df_auditoria.groupby("Clase").agg(
    Archivos=("Archivo", "count"),
    Muestras_Totales=("Muestras", "sum"),
    Ventanas_05s=("Muestras", lambda s: len(s) * 39),
    Fs_Promedio_Hz=("Fs_Hz", "mean"),
    DC_Y_Media=("DC_Y_mg", "mean"),
    DC_Z_Media=("DC_Z_mg", "mean"),
    RMS_Total_Media=("RMS_Total_mg", "mean"),
    RMS_Total_DE=("RMS_Total_mg", "std")
).round(2).reset_index()

resumen_subcond = df_auditoria.groupby(["Clase", "Velocidad"]).agg(
    Archivos=("Archivo", "count"),
    DC_X=("DC_X_mg", "mean"),
    DC_Y=("DC_Y_mg", "mean"),
    DC_Z=("DC_Z_mg", "mean"),
    RMS_Media=("RMS_Total_mg", "mean"),
    RMS_DE=("RMS_Total_mg", "std")
).round(2).reset_index()

resumen_clase.to_csv(os.path.join(CARPETA_SALIDA, "tabla_resumen_por_clase.csv"), index=False)
resumen_subcond.to_csv(os.path.join(CARPETA_SALIDA, "tabla_resumen_por_velocidad.csv"), index=False)

print("\n=== TABLA RESUMEN POR CLASE ===")
print(resumen_clase.to_string(index=False))
print("\n=== TABLA RESUMEN POR CLASE Y VELOCIDAD ===")
print(resumen_subcond.to_string(index=False))

# ==============================================================================
# GENERACIÓN DE GRÁFICAS PARA PRESENTACIÓN
# ==============================================================================
paleta_clases = {
    "detenido": "#64748B",
    "normal": "#16A34A",
    "inclinado": "#D97706",
    "sobrecarga": "#DC2626"
}
orden_clases = ["detenido", "normal", "inclinado", "sobrecarga"]

# GRÁFICA 1: Balance del Dataset (Archivos y Ventanas por Clase y Velocidad)
fig, ax = plt.subplots(figsize=(8.5, 4.8))
conteo_pivot = df_auditoria.pivot_table(index="Clase", columns="Velocidad", values="Archivo", aggfunc="count", fill_value=0)
conteo_pivot = conteo_pivot.reindex(orden_clases)
cols_vel = [c for c in ["Estático (0 RPM)", "Baja", "Media", "Alta"] if c in conteo_pivot.columns]
conteo_pivot = conteo_pivot[cols_vel]

conteo_pivot.plot(kind="bar", stacked=True, ax=ax, color=["#94A3B8", "#38BDF8", "#2563EB", "#1E3A8A"], edgecolor="white")
ax.set_title("Distribución del Dataset: 50 Archivos (1,950 Ventanas de 0.5 s)", fontsize=13, fontweight="bold", color="#0A285F", pad=12)
ax.set_xlabel("Clase Operativa del Motor", fontsize=11, fontweight="bold")
ax.set_ylabel("Número de Archivos (.csv)", fontsize=11, fontweight="bold")
ax.set_xticklabels([c.capitalize() for c in orden_clases], rotation=0, fontsize=10)
ax.set_ylim(0, 18)
ax.legend(title="Régimen de Velocidad", frameon=True, facecolor="white")

for i, clase in enumerate(orden_clases):
    total_arch = conteo_pivot.loc[clase].sum()
    total_vent = total_arch * 39
    ax.text(i, total_arch + 0.4, f"{total_arch} arch.\n({total_vent} vent.)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E293B")

plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "01_balance_dataset.png"), dpi=300)
plt.close()

# GRÁFICA 2: Energía Vibracional (RMS Total) por Clase y Velocidad
fig, ax = plt.subplots(figsize=(9.5, 5.2))
sns.boxplot(data=df_auditoria, x="Clase", y="RMS_Total_mg", order=orden_clases,
            palette=paleta_clases, width=0.45, ax=ax, boxprops=dict(alpha=0.25), showfliers=False)
sns.stripplot(data=df_auditoria, x="Clase", y="RMS_Total_mg", order=orden_clases,
              hue="Velocidad", palette="viridis", size=9, jitter=0.15, edgecolor="black", linewidth=0.6, ax=ax)

ax.set_title("Energía Vibracional (RMS Total) según Estado y Régimen de Velocidad", fontsize=13, fontweight="bold", color="#0A285F", pad=12)
ax.set_xlabel("Estado Operativo", fontsize=11, fontweight="bold")
ax.set_ylabel("Aceleración RMS Total (mg)", fontsize=11, fontweight="bold")
ax.set_xticklabels([c.capitalize() for c in orden_clases], fontsize=10)
ax.legend(title="Velocidad del Motor", loc="upper left", frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "02_energia_rms_por_velocidad.png"), dpi=300)
plt.close()

# GRÁFICA 3: Separación Gravitacional Estática (DC_Y vs DC_Z) para Detección de Inclinación
fig, ax = plt.subplots(figsize=(8.5, 5.2))
for clase in orden_clases:
    sub = df_auditoria[df_auditoria["Clase"] == clase]
    ax.scatter(sub["DC_Y_mg"], sub["DC_Z_mg"], label=clase.capitalize(),
               color=paleta_clases[clase], s=75, alpha=0.85, edgecolors="black", linewidth=0.6)

ax.axvline(48.0, color="#94A3B8", linestyle="--", linewidth=1, label="Referencia Horizontal Y (~48 mg)")
ax.axhline(14.0, color="#64748B", linestyle=":", linewidth=1, label="Referencia Horizontal Z (~14 mg)")
ax.set_title("Proyección Gravitacional Estática (Componente DC: Eje Y vs. Eje Z)", fontsize=13, fontweight="bold", color="#0A285F", pad=12)
ax.set_xlabel("Componente Estática DC Eje Y (mg)", fontsize=11, fontweight="bold")
ax.set_ylabel("Componente Estática DC Eje Z (mg)", fontsize=11, fontweight="bold")
ax.legend(frameon=True, loc="best")

plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "03_proyeccion_dc_inclinacion.png"), dpi=300)
plt.close()

# GRÁFICA 4: Comparación de Señales Crudas en el Tiempo (1.0 segundo = 400 muestras)
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
axes = axes.flatten()
tiempo_s = np.arange(400) / 406.66

for idx, clase in enumerate(orden_clases):
    ax = axes[idx]
    if clase in senales_ejemplo:
        x_s, y_s, z_s, fn = senales_ejemplo[clase]
        ax.plot(tiempo_s, x_s, label="Eje X", color="#2563EB", lw=1.0)
        ax.plot(tiempo_s, y_s, label="Eje Y", color="#EA580C", lw=1.0)
        ax.plot(tiempo_s, z_s, label="Eje Z", color="#16A34A", lw=1.0)
        ax.set_title(f"Estado: {clase.upper()} ({fn})", fontsize=10.5, fontweight="bold", color=paleta_clases[clase])
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    if idx in [0, 2]:
        ax.set_ylabel("Aceleración (mg)", fontsize=10, fontweight="bold")
    if idx in [2, 3]:
        ax.set_xlabel("Tiempo (segundos)", fontsize=10, fontweight="bold")

fig.suptitle("Firmas Temporales Triaxiales (LIS3DH) por Condición Operativa", fontsize=13, fontweight="bold", color="#0A285F", y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(CARPETA_SALIDA, "04_firmas_temporales_clases.png"), dpi=300)
plt.close()

print(f"\n[OK] Evaluación completada. Tablas y 4 gráficas guardadas en: '{CARPETA_SALIDA}/'")