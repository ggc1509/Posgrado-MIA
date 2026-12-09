# ==============================================================================
# ASISTENTE DE CAPTURA MANUAL GUIADA POR REPETICIÓN (STM32 + LIS3DH)
# Matriz Experimental:
#   - detenido:   0rpm                (Repeticiones 1 a 5 = 5 archivos)
#   - normal:     baja, media, alta   (Repeticiones 1 a 5 = 15 archivos)
#   - inclinado:  baja, media, alta   (Repeticiones 1 a 5 = 15 archivos)
#   - sobrecarga: baja, media, alta   (Repeticiones 1 a 5 = 15 archivos)
# Salida: Archivos CSV listos para procesar en '02_entrenamiento_motor.py'
# ==============================================================================

import os
import re
import glob
import time
import threading
from datetime import datetime
from collections import deque

import numpy as np
import pandas as pd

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


class CapturaGuiadaApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Asistente de Captura de Datos por Repetición — Motor LIS3DH")
        self.root.geometry("1260x760")
        self.root.configure(bg="#F1F5F9")

        self.carpeta_salida = "datos_nuevos_sitio"
        os.makedirs(self.carpeta_salida, exist_ok=True)
        self.reps_objetivo = 5

        # Los 10 bloques experimentales (10 combinaciones x 5 reps = 50 archivos)
        self.guia_pasos = [
            ("detenido", "0rpm", "BLOQUE 1/10 — DETENIDO (0 RPM): Motor apagado y nivelado sobre la base."),
            ("normal", "baja", "BLOQUE 2/10 — NORMAL (BAJA): Motor nivelado en velocidad BAJA, sin carga."),
            ("normal", "media", "BLOQUE 3/10 — NORMAL (MEDIA): Motor nivelado en velocidad MEDIA, sin carga."),
            ("normal", "alta", "BLOQUE 4/10 — NORMAL (ALTA): Motor nivelado en velocidad ALTA, sin carga."),
            ("inclinado", "baja", "BLOQUE 5/10 — INCLINADO (BAJA): Base con cuña de inclinación, velocidad BAJA."),
            ("inclinado", "media", "BLOQUE 6/10 — INCLINADO (MEDIA): Base con cuña de inclinación, velocidad MEDIA."),
            ("inclinado", "alta", "BLOQUE 7/10 — INCLINADO (ALTA): Base con cuña de inclinación, velocidad ALTA."),
            ("sobrecarga", "baja", "BLOQUE 8/10 — SOBRECARGA (BAJA): Motor nivelado con SOBRECARGA, velocidad BAJA."),
            ("sobrecarga", "media", "BLOQUE 9/10 — SOBRECARGA (MEDIA): Motor nivelado con SOBRECARGA, velocidad MEDIA."),
            ("sobrecarga", "alta", "BLOQUE 10/10 — SOBRECARGA (ALTA): Motor nivelado con SOBRECARGA, velocidad ALTA.")
        ]
        self.indice_guia = 0

        # Variables de control de parámetros
        self.clase_var = tk.StringVar(value="detenido")
        self.velocidad_var = tk.StringVar(value="0rpm")
        self.repeticion_var = tk.IntVar(value=1)
        self.etiqueta_sitio_var = tk.StringVar(value="sitio2")
        self.muestras_objetivo_var = tk.IntVar(value=4000)
        self.cuenta_regresiva_var = tk.IntVar(value=3)

        # Estado de conexión y grabación
        self.conectado = False
        self.grabando = False
        self.en_cuenta_regresiva = False
        self.puerto_serial = None
        self.hilo_serial = None

        self.datos_grabados = []
        self.t_inicio_grabacion = 0.0
        self.ultima_trama = "---"

        # Buffers de visualización en tiempo real
        self.max_vis = 400
        self.buf_x = deque([0.0] * self.max_vis, maxlen=self.max_vis)
        self.buf_y = deque([0.0] * self.max_vis, maxlen=self.max_vis)
        self.buf_z = deque([0.0] * self.max_vis, maxlen=self.max_vis)

        self._construir_ui()
        self._actualizar_puertos()
        self._actualizar_guia_visual()
        self._bucle_ui()

    def _ruta_archivo_actual(self):
        clase = self.clase_var.get()
        vel = self.velocidad_var.get()
        rep = self.repeticion_var.get()
        sitio = self.etiqueta_sitio_var.get().strip() or "sitio2"
        nombre = f"{clase}_{vel}_{sitio}_{rep:02d}.csv"
        return os.path.join(self.carpeta_salida, nombre), nombre

    def _contar_reps_existentes(self, clase, vel):
        sitio = self.etiqueta_sitio_var.get().strip() or "sitio2"
        patron = os.path.join(self.carpeta_salida, f"{clase}_{vel}_{sitio}_*.csv")
        return len(glob.glob(patron))

    def _contar_total_archivos_sitio(self):
        sitio = self.etiqueta_sitio_var.get().strip() or "sitio2"
        patron = os.path.join(self.carpeta_salida, f"*_{sitio}_*.csv")
        return len(glob.glob(patron))

    def _construir_ui(self):
        # --- BARRA SUPERIOR ---
        top_bar = tk.Frame(self.root, bg="#0F172A", pady=10, padx=15)
        top_bar.pack(fill=tk.X)

        tk.Label(top_bar, text="CAPTURA GUIADA POR REPETICIÓN (STM32 + LIS3DH)",
                 fg="white", bg="#0F172A", font=("Segoe UI", 12, "bold")).pack(side=tk.LEFT)

        conn_frame = tk.Frame(top_bar, bg="#0F172A")
        conn_frame.pack(side=tk.RIGHT)

        tk.Label(conn_frame, text="Puerto COM:", fg="#CBD5E1", bg="#0F172A", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 4))
        self.combo_puertos = ttk.Combobox(conn_frame, width=11, state="readonly")
        self.combo_puertos.pack(side=tk.LEFT, padx=3)

        tk.Button(conn_frame, text="↻", command=self._actualizar_puertos, bg="#334155", fg="white",
                  relief=tk.FLAT, padx=6).pack(side=tk.LEFT, padx=3)

        tk.Label(conn_frame, text="Baudios:", fg="#CBD5E1", bg="#0F172A", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(8, 4))
        self.combo_baud = ttk.Combobox(conn_frame, values=["9600", "38400", "57600", "115200", "230400", "460800", "921600"],
                                         width=9, state="readonly")
        self.combo_baud.set("115200")
        self.combo_baud.pack(side=tk.LEFT, padx=3)

        self.btn_conectar = tk.Button(conn_frame, text="🔌 CONECTAR SERIAL", command=self._toggle_serial,
                                      bg="#2563EB", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=12, pady=3)
        self.btn_conectar.pack(side=tk.LEFT, padx=(10, 0))

        # --- BARRA DE ESTADO RX ---
        rx_bar = tk.Frame(self.root, bg="#1E293B", pady=4, padx=15)
        rx_bar.pack(fill=tk.X)
        self.lbl_rx = tk.Label(rx_bar, text="Serial: Desconectado | Última trama: ---",
                               fg="#38BDF8", bg="#1E293B", font=("Consolas", 9))
        self.lbl_rx.pack(side=tk.LEFT)

        self.lbl_progreso_global = tk.Label(rx_bar, text="Progreso Total Sitio: 0 / 50 archivos",
                                            fg="#FACC15", bg="#1E293B", font=("Consolas", 9, "bold"))
        self.lbl_progreso_global.pack(side=tk.RIGHT)

        # --- CONTENEDOR PRINCIPAL ---
        main_frame = tk.Frame(self.root, bg="#F1F5F9", padx=15, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Panel Izquierdo: Asistente Guiado
        left_panel = tk.Frame(main_frame, bg="#F1F5F9", width=460)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        left_panel.pack_propagate(False)

        # Tarjeta 1: Instrucción Guiada y Navegación de Bloques
        guia_card = tk.Frame(left_panel, bg="#EFF6FF", bd=2, relief=tk.GROOVE, padx=14, pady=10)
        guia_card.pack(fill=tk.X, pady=(0, 8))

        cab_guia = tk.Frame(guia_card, bg="#EFF6FF")
        cab_guia.pack(fill=tk.X)
        tk.Label(cab_guia, text="GUÍA DE CONDICIÓN FÍSICA", bg="#EFF6FF", fg="#1D4ED8",
                 font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.lbl_reps_bloque = tk.Label(cab_guia, text="Completadas: 0 / 5", bg="#DBEAFE", fg="#1E3A8A",
                                        font=("Segoe UI", 9, "bold"), padx=8, pady=1)
        self.lbl_reps_bloque.pack(side=tk.RIGHT)

        self.lbl_instruccion = tk.Label(guia_card, text="", bg="#EFF6FF", fg="#0F172A",
                                        font=("Segoe UI", 10, "bold"), wraplength=420, justify=tk.LEFT)
        self.lbl_instruccion.pack(anchor=tk.W, pady=(6, 8))

        nav_guia = tk.Frame(guia_card, bg="#EFF6FF")
        nav_guia.pack(fill=tk.X)
        tk.Button(nav_guia, text="◀ Bloque Anterior", command=self._paso_anterior, bg="#DBEAFE", fg="#1E3A8A",
                  relief=tk.FLAT, padx=8).pack(side=tk.LEFT)
        tk.Button(nav_guia, text="Siguiente Bloque ▶", command=self._paso_siguiente, bg="#DBEAFE", fg="#1E3A8A",
                  relief=tk.FLAT, padx=8).pack(side=tk.RIGHT)

        # Tarjeta 2: Selección Manual de Variación y Repetición
        cfg_card = tk.Frame(left_panel, bg="white", bd=1, relief=tk.SOLID, padx=14, pady=10)
        cfg_card.pack(fill=tk.X, pady=(0, 8))

        tk.Label(cfg_card, text="CONFIGURACIÓN DE LA TOMA INDIVIDUAL", bg="white", fg="#0F172A",
                 font=("Segoe UI", 9, "bold")).grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 6))

        tk.Label(cfg_card, text="Clase Operativa:", bg="white", font=("Segoe UI", 9)).grid(row=1, column=0, sticky=tk.W, pady=2)
        self.cb_clase = ttk.Combobox(cfg_card, textvariable=self.clase_var,
                                     values=["detenido", "normal", "inclinado", "sobrecarga"], width=18, state="readonly")
        self.cb_clase.grid(row=1, column=1, sticky=tk.E, pady=2)
        self.cb_clase.bind("<<ComboboxSelected>>", self._al_cambiar_clase)

        tk.Label(cfg_card, text="Régimen Velocidad:", bg="white", font=("Segoe UI", 9)).grid(row=2, column=0, sticky=tk.W, pady=2)
        self.cb_vel = ttk.Combobox(cfg_card, textvariable=self.velocidad_var,
                                   values=["0rpm", "baja", "media", "alta"], width=18, state="readonly")
        self.cb_vel.grid(row=2, column=1, sticky=tk.E, pady=2)
        self.cb_vel.bind("<<ComboboxSelected>>", lambda e: self._refrescar_contadores_ui())

        tk.Label(cfg_card, text="Repetición a Grabar (1–5):", bg="white", font=("Segoe UI", 9, "bold"),
                 fg="#1D4ED8").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.cb_rep = ttk.Combobox(cfg_card, textvariable=self.repeticion_var,
                                   values=[1, 2, 3, 4, 5], width=18, state="readonly")
        self.cb_rep.grid(row=3, column=1, sticky=tk.E, pady=2)
        self.cb_rep.bind("<<ComboboxSelected>>", lambda e: self._refrescar_contadores_ui())

        tk.Label(cfg_card, text="Muestras por Toma:", bg="white", font=("Segoe UI", 9)).grid(row=4, column=0, sticky=tk.W, pady=2)
        ttk.Combobox(cfg_card, textvariable=self.muestras_objetivo_var,
                     values=[2000, 4000, 6000, 8000], width=18, state="readonly").grid(row=4, column=1, sticky=tk.E, pady=2)

        tk.Label(cfg_card, text="Espera Previa (seg):", bg="white", font=("Segoe UI", 9)).grid(row=5, column=0, sticky=tk.W, pady=2)
        ttk.Combobox(cfg_card, textvariable=self.cuenta_regresiva_var,
                     values=[0, 2, 3, 5], width=18, state="readonly").grid(row=5, column=1, sticky=tk.E, pady=2)

        tk.Label(cfg_card, text="Identificador Sitio:", bg="white", font=("Segoe UI", 9)).grid(row=6, column=0, sticky=tk.W, pady=2)
        ent_sitio = tk.Entry(cfg_card, textvariable=self.etiqueta_sitio_var, width=21)
        ent_sitio.grid(row=6, column=1, sticky=tk.E, pady=2)
        ent_sitio.bind("<KeyRelease>", lambda e: self._refrescar_contadores_ui())

        self.lbl_archivo_destino = tk.Label(cfg_card, text="Archivo destino: detenido_0rpm_sitio2_01.csv",
                                            bg="#F8FAFC", fg="#334155", font=("Consolas", 8, "bold"), padx=6, pady=3)
        self.lbl_archivo_destino.grid(row=7, column=0, columnspan=2, sticky=tk.EW, pady=(6, 0))

        cfg_card.columnconfigure(1, weight=1)

        # Tarjeta 3: Control de Grabación Individual y Progreso
        rec_card = tk.Frame(left_panel, bg="white", bd=1, relief=tk.SOLID, padx=14, pady=10)
        rec_card.pack(fill=tk.X, pady=(0, 8))

        botones_rec = tk.Frame(rec_card, bg="white")
        botones_rec.pack(fill=tk.X)

        self.btn_grabar = tk.Button(botones_rec, text="● GRABAR REPETICIÓN SELECCIONADA", command=self._iniciar_secuencia_grabacion,
                                    bg="#16A34A", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, pady=7)
        self.btn_grabar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_cancelar = tk.Button(botones_rec, text="⏹ CANCELAR", command=self._cancelar_grabacion,
                                      bg="#DC2626", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, pady=7, padx=10,
                                      state=tk.DISABLED)
        self.btn_cancelar.pack(side=tk.RIGHT)

        self.lbl_estado_rec = tk.Label(rec_card, text="Ajusta el motor y presiona Grabar.", bg="white", fg="#475569",
                                       font=("Segoe UI", 9, "bold"))
        self.lbl_estado_rec.pack(anchor=tk.W, pady=(6, 4))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Rec.Horizontal.TProgressbar", troughcolor="#E2E8F0", background="#16A34A", thickness=14)
        self.pb_rec = ttk.Progressbar(rec_card, style="Rec.Horizontal.TProgressbar", maximum=100, value=0)
        self.pb_rec.pack(fill=tk.X)

        # Tarjeta 4: Historial de Archivos Guardados
        hist_card = tk.Frame(left_panel, bg="white", bd=1, relief=tk.SOLID, padx=14, pady=10)
        hist_card.pack(fill=tk.BOTH, expand=True)

        tk.Label(hist_card, text=f"HISTORIAL DE CAPTURAS EN '{self.carpeta_salida}/'", bg="white", fg="#0F172A",
                 font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 4))

        self.txt_historial = tk.Text(hist_card, height=6, font=("Consolas", 8), bg="#F8FAFC", fg="#1E293B", relief=tk.FLAT)
        self.txt_historial.pack(fill=tk.BOTH, expand=True)

        # Panel Derecho: Oscilograma en Tiempo Real
        right_panel = tk.Frame(main_frame, bg="white", bd=1, relief=tk.SOLID, padx=10, pady=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(7.5, 5.5), dpi=100)
        self.ax_xyz = self.fig.add_subplot(211)
        self.ax_dc = self.fig.add_subplot(212)
        self.fig.subplots_adjust(hspace=0.38, left=0.10, right=0.97, top=0.93, bottom=0.10)

        idx = np.arange(self.max_vis)
        self.line_x, = self.ax_xyz.plot(idx, np.zeros(self.max_vis), label="Eje X (mg)", color="#2563EB", lw=1.1)
        self.line_y, = self.ax_xyz.plot(idx, np.zeros(self.max_vis), label="Eje Y (mg)", color="#EA580C", lw=1.1)
        self.line_z, = self.ax_xyz.plot(idx, np.zeros(self.max_vis), label="Eje Z (mg)", color="#16A34A", lw=1.1)
        self.ax_xyz.set_title("Monitor de Señal Cruda Triaxial (Verificación en Vivo)", fontsize=11, fontweight="bold")
        self.ax_xyz.set_ylabel("Aceleración (mg)", fontsize=10)
        self.ax_xyz.set_ylim(-1200, 300)
        self.ax_xyz.grid(True, alpha=0.3)
        self.ax_xyz.legend(loc="upper right", ncol=3, fontsize=9)

        self.line_y_zoom, = self.ax_dc.plot(idx, np.zeros(self.max_vis), label="Eje Y (Nivel)", color="#EA580C", lw=1.3)
        self.line_z_zoom, = self.ax_dc.plot(idx, np.zeros(self.max_vis), label="Eje Z (Nivel)", color="#16A34A", lw=1.3)
        self.ax_dc.set_title("Detalle de Ejes Y - Z (Inclinación y Vibración Radial)", fontsize=11, fontweight="bold")
        self.ax_dc.set_xlabel("Muestras recientes", fontsize=10)
        self.ax_dc.set_ylabel("Aceleración (mg)", fontsize=10)
        self.ax_dc.set_ylim(-250, 250)
        self.ax_dc.grid(True, alpha=0.3)
        self.ax_dc.legend(loc="upper right", ncol=2, fontsize=9)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _al_cambiar_clase(self, event=None):
        if self.clase_var.get() == "detenido":
            self.cb_vel["values"] = ["0rpm"]
            self.velocidad_var.set("0rpm")
        else:
            self.cb_vel["values"] = ["baja", "media", "alta"]
            if self.velocidad_var.get() == "0rpm":
                self.velocidad_var.set("baja")
        self._refrescar_contadores_ui()

    def _actualizar_puertos(self):
        if SERIAL_DISPONIBLE:
            puertos = [p.device for p in serial.tools.list_ports.comports()]
            self.combo_puertos["values"] = puertos
            if puertos:
                self.combo_puertos.current(0)

    def _refrescar_contadores_ui(self):
        clase = self.clase_var.get()
        vel = self.velocidad_var.get()
        reps = self._contar_reps_existentes(clase, vel)
        total = self._contar_total_archivos_sitio()
        ruta, nombre_archivo = self._ruta_archivo_actual()

        existe_actual = os.path.exists(ruta)
        estado_archivo = " [YA EXISTE - SE SOBRESCRIBIRÁ]" if existe_actual else " [NUEVO]"
        self.lbl_archivo_destino.config(
            text=f"Destino: {nombre_archivo}{estado_archivo}",
            fg="#B45309" if existe_actual else "#15803D"
        )

        color_badge = "#DCFCE7" if reps >= self.reps_objetivo else "#DBEAFE"
        fg_badge = "#15803D" if reps >= self.reps_objetivo else "#1E3A8A"
        self.lbl_reps_bloque.config(text=f"Completadas ({clase}-{vel}): {reps} / {self.reps_objetivo}",
                                    bg=color_badge, fg=fg_badge)
        self.lbl_progreso_global.config(text=f"Progreso Total Sitio: {total} / 50 archivos")

    def _actualizar_guia_visual(self):
        clase, vel, texto = self.guia_pasos[self.indice_guia]
        self.clase_var.set(clase)
        self._al_cambiar_clase()
        self.velocidad_var.set(vel)
        self.repeticion_var.set(1)
        self.lbl_instruccion.config(text=texto)
        self._refrescar_contadores_ui()

    def _paso_anterior(self):
        if not self.grabando and not self.en_cuenta_regresiva:
            self.indice_guia = (self.indice_guia - 1) % len(self.guia_pasos)
            self._actualizar_guia_visual()

    def _paso_siguiente(self):
        if not self.grabando and not self.en_cuenta_regresiva:
            self.indice_guia = (self.indice_guia + 1) % len(self.guia_pasos)
            self._actualizar_guia_visual()

    def _toggle_serial(self):
        if not self.conectado:
            if not SERIAL_DISPONIBLE:
                messagebox.showerror("Error", "Instala pyserial (`pip install pyserial`).")
                return
            puerto = self.combo_puertos.get()
            if not puerto:
                messagebox.showwarning("Aviso", "Selecciona un puerto COM.")
                return
            try:
                baud = int(self.combo_baud.get())
                self.puerto_serial = serial.Serial(puerto, baud, timeout=0.5)
                self.puerto_serial.reset_input_buffer()
                self.conectado = True
                self.btn_conectar.config(text="⏹ DESCONECTAR", bg="#DC2626")
                self.hilo_serial = threading.Thread(target=self._bucle_lectura_serial, daemon=True)
                self.hilo_serial.start()
            except Exception as e:
                messagebox.showerror("Error Serial", f"No se pudo abrir {puerto}:\n{e}")
        else:
            self._cancelar_grabacion()
            self.conectado = False
            if self.puerto_serial and self.puerto_serial.is_open:
                self.puerto_serial.close()
            self.btn_conectar.config(text="🔌 CONECTAR SERIAL", bg="#2563EB")

    def _parsear_linea(self, linea):
        if ":" in linea and "-" in linea and "," in linea:
            linea = linea.split(",", 1)[1]
        nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", linea)
        if len(nums) >= 3:
            return float(nums[-3]), float(nums[-2]), float(nums[-1])
        return None

    def _bucle_lectura_serial(self):
        while self.conectado:
            try:
                if self.puerto_serial.in_waiting == 0:
                    time.sleep(0.001)
                    continue
                linea = self.puerto_serial.readline().decode("utf-8", errors="ignore").strip()
                if not linea:
                    continue
                self.ultima_trama = linea[:60]
                parsed = self._parsear_linea(linea)
                if parsed is None:
                    continue

                x, y, z = parsed
                self.buf_x.append(x)
                self.buf_y.append(y)
                self.buf_z.append(z)

                if self.grabando:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    self.datos_grabados.append((ts, x, y, z))
                    if len(self.datos_grabados) >= self.muestras_objetivo_var.get():
                        self.grabando = False
                        self.root.after(0, self._finalizar_y_guardar_captura)
            except Exception:
                time.sleep(0.005)

    def _iniciar_secuencia_grabacion(self):
        if not self.conectado:
            messagebox.showwarning("Aviso", "Conecta primero el puerto COM del STM32.")
            return
        if self.grabando or self.en_cuenta_regresiva:
            return

        ruta, nombre_archivo = self._ruta_archivo_actual()
        if os.path.exists(ruta):
            resp = messagebox.askyesno(
                "Archivo Existente",
                f"El archivo '{nombre_archivo}' ya existe.\n¿Deseas sobrescribir esta repetición?"
            )
            if not resp:
                return

        self.en_cuenta_regresiva = True
        self.btn_grabar.config(state=tk.DISABLED, bg="#94A3B8")
        self.btn_cancelar.config(state=tk.NORMAL)
        self.pb_rec["value"] = 0

        seg_espera = self.cuenta_regresiva_var.get()
        self._tick_cuenta_regresiva(seg_espera)

    def _cancelar_grabacion(self):
        self.en_cuenta_regresiva = False
        self.grabando = False
        self.datos_grabados = []
        self.btn_grabar.config(state=tk.NORMAL, bg="#16A34A")
        self.btn_cancelar.config(state=tk.DISABLED)
        self.lbl_estado_rec.config(text="Captura cancelada. Ajusta parámetros y vuelve a intentar.", fg="#DC2626")

    def _tick_cuenta_regresiva(self, restante):
        if not self.en_cuenta_regresiva:
            return
        if restante > 0:
            _, nombre_archivo = self._ruta_archivo_actual()
            self.lbl_estado_rec.config(
                text=f"Prepárate para '{nombre_archivo}'... inicia en {restante} s",
                fg="#D97706"
            )
            self.root.after(1000, lambda: self._tick_cuenta_regresiva(restante - 1))
        else:
            self.en_cuenta_regresiva = False
            self.datos_grabados = []
            self.t_inicio_grabacion = time.time()
            self.grabando = True

    def _finalizar_y_guardar_captura(self):
        duracion = max(0.01, time.time() - self.t_inicio_grabacion)
        n_muestras = len(self.datos_grabados)
        fs_real = n_muestras / duracion

        ruta_completa, nombre_archivo = self._ruta_archivo_actual()

        df_out = pd.DataFrame(self.datos_grabados, columns=["Timestamp", "Eje_X", "Eje_Y", "Eje_Z"])
        df_out.to_csv(ruta_completa, index=False)

        dc_y = df_out["Eje_Y"].mean()
        dc_z = df_out["Eje_Z"].mean()
        rms_tot = np.sqrt(np.var(df_out["Eje_X"]) + np.var(df_out["Eje_Y"]) + np.var(df_out["Eje_Z"]))

        resumen = f"✔ {nombre_archivo} ({n_muestras}m @ {fs_real:.1f}Hz | DC_Y={dc_y:.1f}, DC_Z={dc_z:.1f}, RMS={rms_tot:.1f})\n"
        self.txt_historial.insert(tk.END, resumen)
        self.txt_historial.see(tk.END)

        self.pb_rec["value"] = 100
        self.btn_grabar.config(state=tk.NORMAL, bg="#16A34A")
        self.btn_cancelar.config(state=tk.DISABLED)

        # Sugerir automáticamente el número de la siguiente repetición en el selector (sin iniciar grabación)
        rep_actual = self.repeticion_var.get()
        if rep_actual < self.reps_objetivo:
            self.repeticion_var.set(rep_actual + 1)
            self.lbl_estado_rec.config(
                text=f"✔ Guardado '{nombre_archivo}'. Listo para grabar Repetición {rep_actual + 1}.",
                fg="#15803D"
            )
        else:
            self.lbl_estado_rec.config(
                text=f"✔ Guardado '{nombre_archivo}' (5/5 completadas). Cambia de bloque o velocidad cuando estés listo.",
                fg="#1D4ED8"
            )

        self._refrescar_contadores_ui()

    def _bucle_ui(self):
        estado_rx = "CONECTADO" if self.conectado else "DESCONECTADO"
        self.lbl_rx.config(text=f"Serial: {estado_rx} | Última trama: {self.ultima_trama}")

        if self.grabando:
            obj = max(1, self.muestras_objetivo_var.get())
            act = len(self.datos_grabados)
            pct = min(100.0, (act / obj) * 100.0)
            self.pb_rec["value"] = pct

            _, nombre_archivo = self._ruta_archivo_actual()
            self.lbl_estado_rec.config(
                text=f"● GRABANDO '{nombre_archivo}': {act} / {obj} muestras ({pct:.0f}%)",
                fg="#DC2626"
            )

        if self.conectado:
            arr_x = np.array(self.buf_x)
            arr_y = np.array(self.buf_y)
            arr_z = np.array(self.buf_z)

            self.line_x.set_ydata(arr_x)
            self.line_y.set_ydata(arr_y)
            self.line_z.set_ydata(arr_z)

            self.line_y_zoom.set_ydata(arr_y)
            self.line_z_zoom.set_ydata(arr_z)

            self.canvas.draw()

        self.root.after(120, self._bucle_ui)


if __name__ == "__main__":
    root = tk.Tk()
    app = CapturaGuiadaApp(root)
    root.mainloop()