# ==============================================================================
# APLICACIÓN DE MONITOREO Y DIAGNÓSTICO EN TIEMPO REAL (4 CLASES OPERATIVAS)
# Hardware: STM32 + Acelerómetro Triaxial LIS3DH (@ ~407 Hz)
# Modelo: Random Forest (modelo_motor_rf.pkl - Calibrado Mesa 1)
# Clases: detenido, normal, inclinado, sobrecarga
# ==============================================================================

import os
import re
import time
import threading
from collections import deque
import joblib
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis

import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import serial
    import serial.tools.list_ports
    SERIAL_DISPONIBLE = True
except ImportError:
    SERIAL_DISPONIBLE = False


# ==============================================================================
# 1. FUNCIÓN DE EXTRACCIÓN DE CARACTERÍSTICAS (IDÉNTICA AL ENTRENAMIENTO)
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

        # Centroide espectral y razón RMS/Frecuencia (compensación por velocidad)
        suma_esp = np.sum(espectro[1:])
        cent = np.sum(freqs[1:] * espectro[1:]) / suma_esp if suma_esp > 1e-6 else 0.0
        feats[f'cent_{eje}'] = cent
        feats[f'rms_fdom_{eje}'] = rms / (fdom + 1.0)

    # Magnitudes globales y desviación angular respecto a posición horizontal calibrada
    feats['rms_total'] = np.sqrt(feats['rms_X'] ** 2 + feats['rms_Y'] ** 2 + feats['rms_Z'] ** 2)
    feats['dc_norma'] = np.sqrt(feats['dc_X'] ** 2 + feats['dc_Y'] ** 2 + feats['dc_Z'] ** 2)
    feats['desv_dc_Y'] = abs(feats['dc_Y'] - ref_dc_y)
    feats['desv_dc_Z'] = abs(feats['dc_Z'] - ref_dc_z)
    feats['desv_dc_radial'] = np.sqrt(feats['desv_dc_Y'] ** 2 + feats['desv_dc_Z'] ** 2)

    return feats


# ==============================================================================
# 2. CLASE PRINCIPAL DE LA INTERFAZ GRÁFICA (TKINTER)
# ==============================================================================
class MonitorMotorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema Inteligente de Diagnóstico de Motor Triaxial (LIS3DH + Random Forest)")
        self.root.geometry("1240x760")
        self.root.configure(bg="#F1F5F9")

        # Busca modelo_motor_rf.pkl en la misma carpeta donde está este script
        dir_script = os.path.dirname(os.path.abspath(__file__))
        ruta_modelo = os.path.join(dir_script, "modelo_motor_rf.pkl")
        if not os.path.exists(ruta_modelo):
            ruta_modelo = "modelo_motor_rf.pkl"

        if not os.path.exists(ruta_modelo):
            messagebox.showerror("Error Crítico", f"No se encontró 'modelo_motor_rf.pkl'.\nColócalo junto a este script.")
            self.root.destroy()
            return

        paquete = joblib.load(ruta_modelo)
        self.modelo = paquete["modelo"]
        self.columnas_features = paquete["columnas"]
        self.fs = paquete.get("fs", 406.66)
        self.ventana = paquete.get("ventana", 200)
        self.clases_modelo = list(paquete["clases"])
        self.ref_dc_y = paquete.get("ref_dc_y", 48.0)
        self.ref_dc_z = paquete.get("ref_dc_z", 14.0)

        self.estilos_estado = {
            "detenido": {
                "titulo": "MOTOR DETENIDO",
                "desc": "Equipo en reposo sin rotación activa (RMS basal).",
                "color": "#475569",
                "bg": "#E2E8F0"
            },
            "normal": {
                "titulo": "OPERACIÓN NORMAL",
                "desc": "Vibración y nivelación dentro de parámetros nominales.",
                "color": "#15803D",
                "bg": "#DCFCE7"
            },
            "inclinado": {
                "titulo": "ALERTA: INCLINACIÓN",
                "desc": "Desnivel detectado en la base del motor (desviación DC).",
                "color": "#B45309",
                "bg": "#FEF3C7"
            },
            "sobrecarga": {
                "titulo": "PELIGRO: SOBRECARGA",
                "desc": "Esfuerzo mecánico excesivo y alta energía vibracional.",
                "color": "#B91C1C",
                "bg": "#FEE2E2"
            }
        }

        self.max_grafica = 400
        self.buf_x = deque([0.0] * self.max_grafica, maxlen=self.max_grafica)
        self.buf_y = deque([0.0] * self.max_grafica, maxlen=self.max_grafica)
        self.buf_z = deque([0.0] * self.max_grafica, maxlen=self.max_grafica)

        self.ejecutando = False
        self.hilo_lectura = None
        self.puerto_serial = None
        self.modo_simulacion = tk.BooleanVar(value=False)
        self.estado_simulado = tk.StringVar(value="normal")

        # Variables de diagnóstico de recepción
        self.total_muestras_recibidas = 0
        self.ultima_trama_cruda = "Sin datos aún..."

        self.estado_actual = "detenido"
        self.probs_actuales = {c: 0.0 for c in ["detenido", "normal", "inclinado", "sobrecarga"]}
        self.probs_actuales["detenido"] = 100.0
        self.metricas_live = {"rms": 0.0, "fdom": 0.0, "dc_y": 0.0, "dc_z": 0.0}

        self._construir_ui()
        self._actualizar_puertos()
        self._bucle_actualizacion_ui()

    def _construir_ui(self):
        # --- BARRA SUPERIOR DE CONEXIÓN ---
        top_frame = tk.Frame(self.root, bg="#0F172A", pady=10, padx=15)
        top_frame.pack(fill=tk.X)

        tk.Label(top_frame, text="DIAGNÓSTICO DE MOTOR EN TIEMPO REAL", fg="white", bg="#0F172A",
                 font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT)

        controles_frame = tk.Frame(top_frame, bg="#0F172A")
        controles_frame.pack(side=tk.RIGHT)

        tk.Label(controles_frame, text="Puerto COM:", fg="#CBD5E1", bg="#0F172A", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 5))
        self.combo_puertos = ttk.Combobox(controles_frame, width=12, state="readonly")
        self.combo_puertos.pack(side=tk.LEFT, padx=3)

        tk.Button(controles_frame, text="↻", command=self._actualizar_puertos, bg="#334155", fg="white",
                  relief=tk.FLAT, padx=6).pack(side=tk.LEFT, padx=3)

        tk.Label(controles_frame, text="Baudios:", fg="#CBD5E1", bg="#0F172A", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(8, 4))
        self.combo_baud = ttk.Combobox(controles_frame, values=["9600", "38400", "57600", "115200", "230400", "460800", "921600"], width=9, state="readonly")
        self.combo_baud.set("115200")
        self.combo_baud.pack(side=tk.LEFT, padx=3)

        tk.Checkbutton(controles_frame, text="Simulador", variable=self.modo_simulacion, bg="#0F172A", fg="#38BDF8",
                       selectcolor="#1E293B", activebackground="#0F172A", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(10, 4))

        self.combo_sim = ttk.Combobox(controles_frame, textvariable=self.estado_simulado,
                                      values=["detenido", "normal", "inclinado", "sobrecarga"], width=11, state="readonly")
        self.combo_sim.pack(side=tk.LEFT, padx=3)

        self.btn_conectar = tk.Button(controles_frame, text="▶ INICIAR MONITOREO", command=self._toggle_conexion,
                                      bg="#16A34A", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=12, pady=3)
        self.btn_conectar.pack(side=tk.LEFT, padx=(12, 0))

        # --- BARRA DE ESTADO DE RECEPCIÓN SERIAL ---
        status_bar = tk.Frame(self.root, bg="#1E293B", pady=4, padx=15)
        status_bar.pack(fill=tk.X)
        self.lbl_status_rx = tk.Label(status_bar, text="Estado RX: En espera | Muestras recibidas: 0 | Última trama: ---",
                                      fg="#38BDF8", bg="#1E293B", font=("Consolas", 9))
        self.lbl_status_rx.pack(side=tk.LEFT)

        tk.Label(status_bar, text=f"Ref. Horizontal Calibrada -> DC_Y: {self.ref_dc_y:.1f} mg | DC_Z: {self.ref_dc_z:.1f} mg",
                 fg="#FACC15", bg="#1E293B", font=("Consolas", 9, "bold")).pack(side=tk.RIGHT)

        # --- CONTENEDOR PRINCIPAL ---
        main_frame = tk.Frame(self.root, bg="#F1F5F9", padx=15, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_panel = tk.Frame(main_frame, bg="#F1F5F9", width=410)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        left_panel.pack_propagate(False)

        self.card_estado = tk.Frame(left_panel, bg="#E2E8F0", bd=2, relief=tk.GROOVE, padx=15, pady=16)
        self.card_estado.pack(fill=tk.X, pady=(0, 12))

        tk.Label(self.card_estado, text="ESTADO OPERATIVO DETECTADO", bg="#E2E8F0", fg="#475569",
                 font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)
        self.lbl_estado_titulo = tk.Label(self.card_estado, text="MOTOR DETENIDO", bg="#E2E8F0", fg="#475569",
                                          font=("Segoe UI", 18, "bold"))
        self.lbl_estado_titulo.pack(anchor=tk.W, pady=(4, 4))
        self.lbl_estado_desc = tk.Label(self.card_estado, text="Esperando inicio de adquisición...", bg="#E2E8F0",
                                        fg="#334155", font=("Segoe UI", 10), wraplength=365, justify=tk.LEFT)
        self.lbl_estado_desc.pack(anchor=tk.W)

        prob_card = tk.Frame(left_panel, bg="white", bd=1, relief=tk.SOLID, padx=15, pady=14)
        prob_card.pack(fill=tk.X, pady=(0, 12))

        tk.Label(prob_card, text="PROBABILIDAD POR CLASE (RANDOM FOREST)", bg="white", fg="#0F172A",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 10))

        self.barras_prob = {}
        self.lbls_prob = {}
        orden_ui = [
            ("detenido", "Detenido (0 RPM)", "#64748B"),
            ("normal", "Operación Normal", "#16A34A"),
            ("inclinado", "Inclinación Base", "#D97706"),
            ("sobrecarga", "Sobrecarga Mecánica", "#DC2626")
        ]

        style = ttk.Style()
        style.theme_use('clam')

        for clave, etiqueta, color in orden_ui:
            fila = tk.Frame(prob_card, bg="white")
            fila.pack(fill=tk.X, pady=5)

            cab = tk.Frame(fila, bg="white")
            cab.pack(fill=tk.X)
            tk.Label(cab, text=etiqueta, bg="white", fg="#1E293B", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
            lbl_pct = tk.Label(cab, text="0.0%", bg="white", fg=color, font=("Segoe UI", 10, "bold"))
            lbl_pct.pack(side=tk.RIGHT)

            style_name = f"{clave}.Horizontal.TProgressbar"
            style.configure(style_name, troughcolor="#E2E8F0", background=color, thickness=14)
            pb = ttk.Progressbar(fila, style=style_name, maximum=100, value=0)
            pb.pack(fill=tk.X, pady=(2, 0))

            self.barras_prob[clave] = pb
            self.lbls_prob[clave] = lbl_pct

        kpi_card = tk.Frame(left_panel, bg="white", bd=1, relief=tk.SOLID, padx=15, pady=14)
        kpi_card.pack(fill=tk.BOTH, expand=True)

        tk.Label(kpi_card, text="PARÁMETROS FÍSICOS EN VENTANA (0.5 s)", bg="white", fg="#0F172A",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 8))

        self.lbl_kpi_rms = tk.Label(kpi_card, text="• Vibración RMS Total: 0.0 mg", bg="white", fg="#334155", font=("Segoe UI", 10))
        self.lbl_kpi_rms.pack(anchor=tk.W, pady=3)
        self.lbl_kpi_fdom = tk.Label(kpi_card, text="• Frecuencia Dominante: 0.0 Hz", bg="white", fg="#334155", font=("Segoe UI", 10))
        self.lbl_kpi_fdom.pack(anchor=tk.W, pady=3)
        self.lbl_kpi_dcy = tk.Label(kpi_card, text="• Inclinación Estática Y (DC): 0.0 mg", bg="white", fg="#334155", font=("Segoe UI", 10))
        self.lbl_kpi_dcy.pack(anchor=tk.W, pady=3)
        self.lbl_kpi_dcz = tk.Label(kpi_card, text="• Inclinación Estática Z (DC): 0.0 mg", bg="white", fg="#334155", font=("Segoe UI", 10))
        self.lbl_kpi_dcz.pack(anchor=tk.W, pady=3)

        right_panel = tk.Frame(main_frame, bg="white", bd=1, relief=tk.SOLID, padx=10, pady=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(7.5, 5.5), dpi=100)
        self.ax_acel = self.fig.add_subplot(211)
        self.ax_fft = self.fig.add_subplot(212)
        self.fig.subplots_adjust(hspace=0.38, left=0.10, right=0.97, top=0.93, bottom=0.10)

        t_axis = np.arange(self.max_grafica) / self.fs
        self.line_x, = self.ax_acel.plot(t_axis, np.zeros(self.max_grafica), label="Eje X (mg)", color="#2563EB", lw=1.1)
        self.line_y, = self.ax_acel.plot(t_axis, np.zeros(self.max_grafica), label="Eje Y (mg)", color="#EA580C", lw=1.1)
        self.line_z, = self.ax_acel.plot(t_axis, np.zeros(self.max_grafica), label="Eje Z (mg)", color="#16A34A", lw=1.1)
        self.ax_acel.set_title("Señal Acelerométrica Triaxial en Tiempo Real (LIS3DH)", fontsize=11, fontweight="bold", color="#0F172A")
        self.ax_acel.set_ylabel("Aceleración (mg)", fontsize=10)
        self.ax_acel.set_ylim(-1200, 300)
        self.ax_acel.grid(True, alpha=0.3)
        self.ax_acel.legend(loc="upper right", ncol=3, fontsize=9)

        freqs_init = rfftfreq(self.ventana, d=1.0 / self.fs)
        self.line_fft, = self.ax_fft.plot(freqs_init, np.zeros_like(freqs_init), color="#0F172A", lw=1.3)
        self.ax_fft.set_title("Espectro de Frecuencia Instantáneo (FFT Ventana 200 Muestras)", fontsize=11, fontweight="bold", color="#0F172A")
        self.ax_fft.set_xlabel("Frecuencia (Hz)", fontsize=10)
        self.ax_fft.set_ylabel("Magnitud (mg)", fontsize=10)
        self.ax_fft.set_xlim(0, 150)
        self.ax_fft.set_ylim(0, 80)
        self.ax_fft.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _actualizar_puertos(self):
        if SERIAL_DISPONIBLE:
            puertos = [p.device for p in serial.tools.list_ports.comports()]
            self.combo_puertos["values"] = puertos
            if puertos:
                self.combo_puertos.current(0)

    def _toggle_conexion(self):
        if not self.ejecutando:
            if not self.modo_simulacion.get():
                if not SERIAL_DISPONIBLE:
                    messagebox.showerror("Error", "Instala pyserial (`pip install pyserial`) o activa el Simulador.")
                    return
                puerto = self.combo_puertos.get()
                if not puerto:
                    messagebox.showwarning("Aviso", "Selecciona un puerto COM o activa el modo Simulador.")
                    return
                try:
                    baud = int(self.combo_baud.get())
                    self.puerto_serial = serial.Serial(puerto, baud, timeout=0.5)
                    self.puerto_serial.reset_input_buffer()
                except Exception as e:
                    messagebox.showerror("Error Serial", f"No se pudo abrir {puerto}:\n{e}")
                    return

            self.total_muestras_recibidas = 0
            self.ejecutando = True
            self.btn_conectar.config(text="⏹ DETENER", bg="#DC2626")
            self.hilo_lectura = threading.Thread(target=self._bucle_adquisicion, daemon=True)
            self.hilo_lectura.start()
        else:
            self.ejecutando = False
            if self.puerto_serial and self.puerto_serial.is_open:
                self.puerto_serial.close()
            self.btn_conectar.config(text="▶ INICIAR MONITOREO", bg="#16A34A")

    def _generar_muestra_simulada(self, t):
        est = self.estado_simulado.get()
        if est == "detenido":
            return -980 + np.random.normal(0, 3), self.ref_dc_y + np.random.normal(0, 3), self.ref_dc_z + np.random.normal(0, 3)
        elif est == "normal":
            vib = 45 * np.sin(2 * np.pi * 32 * t) + np.random.normal(0, 12)
            return -980 + vib, self.ref_dc_y + 0.7 * vib, self.ref_dc_z + 0.5 * vib
        elif est == "inclinado":
            vib = 35 * np.sin(2 * np.pi * 35 * t) + np.random.normal(0, 12)
            return -940 + vib, self.ref_dc_y + 65 + 0.6 * vib, self.ref_dc_z + 90 + 0.5 * vib
        else:  # sobrecarga
            vib = 110 * np.sin(2 * np.pi * 36 * t) + 55 * np.sin(2 * np.pi * 72 * t) + np.random.normal(0, 25)
            return -970 + vib, self.ref_dc_y + 0.8 * vib, self.ref_dc_z + 0.7 * vib

    def _parsear_linea_serial(self, linea):
        if ":" in linea and "-" in linea and "," in linea:
            linea = linea.split(",", 1)[1]
        nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", linea)
        if len(nums) >= 3:
            return float(nums[-3]), float(nums[-2]), float(nums[-1])
        return None

    def _bucle_adquisicion(self):
        contador_muestras = 0
        t_sim = 0.0
        dt = 1.0 / self.fs

        while self.ejecutando:
            try:
                if self.modo_simulacion.get():
                    x, y, z = self._generar_muestra_simulada(t_sim)
                    self.ultima_trama_cruda = f"[SIM] {x:.1f}, {y:.1f}, {z:.1f}"
                    t_sim += dt
                    time.sleep(dt)
                else:
                    if self.puerto_serial.in_waiting == 0:
                        time.sleep(0.001)
                        continue
                    linea = self.puerto_serial.readline().decode("utf-8", errors="ignore").strip()
                    if not linea:
                        continue
                    self.ultima_trama_cruda = linea[:65]
                    parsed = self._parsear_linea_serial(linea)
                    if parsed is None:
                        continue
                    x, y, z = parsed

                self.buf_x.append(x)
                self.buf_y.append(y)
                self.buf_z.append(z)
                self.total_muestras_recibidas += 1
                contador_muestras += 1

                if contador_muestras >= 50 and self.total_muestras_recibidas >= self.ventana:
                    contador_muestras = 0
                    seg_x = np.array(list(self.buf_x)[-self.ventana:])
                    seg_y = np.array(list(self.buf_y)[-self.ventana:])
                    seg_z = np.array(list(self.buf_z)[-self.ventana:])

                    feats = extraer_features_ventana(
                        seg_x, seg_y, seg_z,
                        fs=self.fs,
                        ref_dc_y=self.ref_dc_y,
                        ref_dc_z=self.ref_dc_z
                    )
                    df_in = pd.DataFrame([feats])[self.columnas_features]

                    pred = self.modelo.predict(df_in)[0]
                    probs = self.modelo.predict_proba(df_in)[0]

                    self.estado_actual = pred
                    for cls, p in zip(self.clases_modelo, probs):
                        self.probs_actuales[cls] = p * 100.0

                    self.metricas_live = {
                        "rms": feats["rms_total"],
                        "fdom": feats["fdom_X"],
                        "dc_y": feats["dc_Y"],
                        "dc_z": feats["dc_Z"]
                    }
            except Exception as e:
                self.ultima_trama_cruda = f"Error RX: {str(e)[:50]}"
                time.sleep(0.01)

    def _bucle_actualizacion_ui(self):
        estado_txt = "ACTIVO" if self.ejecutando else "DETENIDO"
        self.lbl_status_rx.config(
            text=f"Estado RX: {estado_txt} | Muestras recibidas: {self.total_muestras_recibidas} | Última trama: {self.ultima_trama_cruda}"
        )

        est = self.estilos_estado.get(self.estado_actual, self.estilos_estado["detenido"])
        self.card_estado.config(bg=est["bg"])
        self.lbl_estado_titulo.config(text=est["titulo"], bg=est["bg"], fg=est["color"])
        self.lbl_estado_desc.config(text=est["desc"], bg=est["bg"])

        for clave, pb in self.barras_prob.items():
            val = self.probs_actuales.get(clave, 0.0)
            pb["value"] = val
            self.lbls_prob[clave].config(text=f"{val:.1f}%")

        self.lbl_kpi_rms.config(text=f"• Vibración RMS Total: {self.metricas_live['rms']:.1f} mg")
        self.lbl_kpi_fdom.config(text=f"• Frecuencia Dominante: {self.metricas_live['fdom']:.1f} Hz")
        self.lbl_kpi_dcy.config(text=f"• Inclinación Estática Y (DC): {self.metricas_live['dc_y']:.1f} mg")
        self.lbl_kpi_dcz.config(text=f"• Inclinación Estática Z (DC): {self.metricas_live['dc_z']:.1f} mg")

        if self.ejecutando and self.total_muestras_recibidas > 0:
            arr_x = np.array(self.buf_x)
            arr_y = np.array(self.buf_y)
            arr_z = np.array(self.buf_z)

            self.line_x.set_ydata(arr_x)
            self.line_y.set_ydata(arr_y)
            self.line_z.set_ydata(arr_z)

            if self.total_muestras_recibidas >= self.ventana:
                seg_fft = arr_x[-self.ventana:] - np.mean(arr_x[-self.ventana:])
                mag_fft = np.abs(rfft(seg_fft)) / (self.ventana / 2.0)
                self.line_fft.set_ydata(mag_fft)
                max_mag = max(40.0, np.max(mag_fft[1:]) * 1.2)
                self.ax_fft.set_ylim(0, max_mag)

            self.canvas.draw()

        self.root.after(120, self._bucle_actualizacion_ui)


if __name__ == "__main__":
    root = tk.Tk()
    app = MonitorMotorApp(root)
    root.mainloop()