import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import serial
import serial.tools.list_ports
import threading
import queue
import csv
import re
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from collections import deque

class SerialDAQApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Adquisición LIS3DH (3 Ejes) - STM32F410")
        self.root.geometry("980x660")

        # Variables de estado
        self.serial_port = None
        self.is_connected = False
        self.is_capturing = False
        self.stop_thread = False
        self.data_queue = queue.Queue()

        self.csv_file = None
        self.csv_writer = None
        self.sample_count = 0
        self.target_samples = 0

        # Buffers para los 3 ejes (últimos 150 puntos)
        self.max_plot_points = 150
        self.axis_names = ["Eje_X (mg)", "Eje_Y (mg)", "Eje_Z (mg)"]
        self.plot_data = [deque(maxlen=self.max_plot_points) for _ in range(3)]
        self.lines = []

        self._build_ui()
        self._refresh_ports()
        self._update_gui_loop()

    def _build_ui(self):
        # --- Panel Superior: Conexión Serial ---
        frame_conn = ttk.LabelFrame(self.root, text="1. Conexión Serial (STM32F410 - USART2)", padding=10)
        frame_conn.pack(fill="x", padx=10, pady=5)

        ttk.Label(frame_conn, text="Puerto:").pack(side="left", padx=5)
        self.combo_ports = ttk.Combobox(frame_conn, width=15, state="readonly")
        self.combo_ports.pack(side="left", padx=5)

        ttk.Button(frame_conn, text="↻", width=3, command=self._refresh_ports).pack(side="left", padx=2)

        ttk.Label(frame_conn, text="Baudrate:").pack(side="left", padx=5)
        self.combo_baud = ttk.Combobox(
            frame_conn, width=10, state="readonly",
            values=["9600", "19200", "38400", "57600", "115200", "230400", "460800", "921600"]
        )
        self.combo_baud.set("115200")
        self.combo_baud.pack(side="left", padx=5)

        self.btn_connect = ttk.Button(frame_conn, text="Conectar", command=self._toggle_connection)
        self.btn_connect.pack(side="left", padx=10)

        self.lbl_status = ttk.Label(frame_conn, text="Desconectado", foreground="red", font=("Arial", 9, "bold"))
        self.lbl_status.pack(side="right", padx=10)

        # --- Panel Medio: Configuración de Adquisición y CSV ---
        frame_acq = ttk.LabelFrame(self.root, text="2. Parámetros de Captura y Archivo CSV", padding=10)
        frame_acq.pack(fill="x", padx=10, pady=5)

        # Fila 1: Archivo CSV
        row1 = ttk.Frame(frame_acq)
        row1.pack(fill="x", pady=3)
        ttk.Label(row1, text="Archivo CSV:").pack(side="left", padx=5)
        self.var_filepath = tk.StringVar(value="acelerometro_lis3dh.csv")
        ttk.Entry(row1, textvariable=self.var_filepath, width=48).pack(side="left", padx=5)
        ttk.Button(row1, text="Examinar...", command=self._select_file).pack(side="left", padx=5)

        # Fila 2: Frecuencia, Límite de muestras y Opción de Timestamp
        row2 = ttk.Frame(frame_acq)
        row2.pack(fill="x", pady=5)

        ttk.Label(row2, text="Frecuencia (Hz):").pack(side="left", padx=5)
        self.var_freq_mode = tk.StringVar(value="STM32")
        ttk.Radiobutton(row2, text="Controlada por STM32", variable=self.var_freq_mode, value="STM32", command=self._toggle_freq_entry).pack(side="left", padx=5)
        ttk.Radiobutton(row2, text="Fijar:", variable=self.var_freq_mode, value="MANUAL", command=self._toggle_freq_entry).pack(side="left", padx=2)

        self.var_freq_val = tk.StringVar(value="10")
        self.entry_freq = ttk.Entry(row2, textvariable=self.var_freq_val, width=7, state="disabled")
        self.entry_freq.pack(side="left", padx=2)
        ttk.Label(row2, text="Hz").pack(side="left", padx=(0, 15))

        ttk.Label(row2, text="Núm. de datos (0 = continuo):").pack(side="left", padx=5)
        self.var_num_samples = tk.StringVar(value="0")
        ttk.Entry(row2, textvariable=self.var_num_samples, width=8).pack(side="left", padx=5)

        # Nueva opción: Incluir o no la hora de captura
        self.var_include_timestamp = tk.BooleanVar(value=True)
        self.chk_timestamp = ttk.Checkbutton(
            row2, text="Incluir hora (Timestamp)", variable=self.var_include_timestamp
        )
        self.chk_timestamp.pack(side="left", padx=15)

        # Fila 3: Botones de Inicio / Fin y Contador
        row3 = ttk.Frame(frame_acq)
        row3.pack(fill="x", pady=5)

        self.btn_start = ttk.Button(row3, text="▶ Iniciar Captura", command=self._start_capture, state="disabled")
        self.btn_start.pack(side="left", padx=5)

        self.btn_stop = ttk.Button(row3, text="⏹ Detener Captura", command=self._stop_capture, state="disabled")
        self.btn_stop.pack(side="left", padx=5)

        self.lbl_counter = ttk.Label(row3, text="Muestras capturadas: 0", font=("Arial", 10, "bold"))
        self.lbl_counter.pack(side="right", padx=10)

        # --- Panel Inferior: Visualización en Tiempo Real ---
        paned = ttk.PanedWindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=10, pady=5)

        # Gráfica Matplotlib optimizada
        frame_plot = ttk.LabelFrame(paned, text="Aceleración en Tiempo Real (mg)", padding=5)
        paned.add(frame_plot, weight=3)

        self.fig, self.ax = plt.subplots(figsize=(5.5, 3.8), dpi=100)
        colors = ["#1f77b4", "#2ca02c", "#d62728"]  # Azul (X), Verde (Y), Rojo (Z)
        for i in range(3):
            line, = self.ax.plot([], [], label=self.axis_names[i], color=colors[i], linewidth=1.5)
            self.lines.append(line)

        self.ax.set_xlim(0, self.max_plot_points)
        self.ax.set_ylim(-2000, 2000)
        self.ax.set_xlabel("Muestras recientes")
        self.ax.set_ylabel("Aceleración (mg)")
        self.ax.legend(loc="upper right")
        self.ax.grid(True, linestyle="--", alpha=0.6)

        self.canvas = FigureCanvasTkAgg(self.fig, master=frame_plot)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Consola de texto ASCII
        frame_console = ttk.LabelFrame(paned, text="Monitor ASCII", padding=5)
        paned.add(frame_console, weight=1)

        self.txt_console = tk.Text(frame_console, width=32, state="disabled", font=("Consolas", 9))
        scrollbar = ttk.Scrollbar(frame_console, command=self.txt_console.yview)
        self.txt_console.configure(yscrollcommand=scrollbar.set)
        self.txt_console.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _toggle_freq_entry(self):
        self.entry_freq.config(state="normal" if self.var_freq_mode.get() == "MANUAL" else "disabled")

    def _refresh_ports(self):
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.combo_ports["values"] = ports
        if ports:
            self.combo_ports.current(0)

    def _select_file(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
            title="Guardar datos como..."
        )
        if filepath:
            self.var_filepath.set(filepath)

    def _toggle_connection(self):
        if not self.is_connected:
            port = self.combo_ports.get()
            baud = int(self.combo_baud.get())
            if not port:
                messagebox.showwarning("Advertencia", "Selecciona un puerto COM válido.")
                return
            try:
                self.serial_port = serial.Serial(port, baud, timeout=0.1)
                self.serial_port.reset_input_buffer()
                self.is_connected = True
                self.stop_thread = False
                self.read_thread = threading.Thread(target=self._serial_reader_worker, daemon=True)
                self.read_thread.start()

                self.btn_connect.config(text="Desconectar")
                self.lbl_status.config(text=f"Conectado ({port})", foreground="green")
                self.btn_start.config(state="normal")
            except Exception as e:
                messagebox.showerror("Error de conexión", f"No se pudo abrir el puerto:\n{e}")
        else:
            if self.is_capturing:
                self._stop_capture()
            self.stop_thread = True
            if self.serial_port and self.serial_port.is_open:
                self.serial_port.close()
            self.is_connected = False
            self.btn_connect.config(text="Conectar")
            self.lbl_status.config(text="Desconectado", foreground="red")
            self.btn_start.config(state="disabled")

    def _start_capture(self):
        try:
            self.target_samples = int(self.var_num_samples.get())
            if self.target_samples < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "El número de datos debe ser un entero positivo (o 0).")
            return

        filepath = self.var_filepath.get().strip()
        if not filepath:
            messagebox.showwarning("Advertencia", "Especifica una ruta para el archivo CSV.")
            return

        include_ts = self.var_include_timestamp.get()

        try:
            self.csv_file = open(filepath, mode="w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv_file)
            headers = (["Timestamp"] if include_ts else []) + self.axis_names
            self.csv_writer.writerow(headers)
        except Exception as e:
            messagebox.showerror("Error de archivo", f"No se pudo crear el CSV:\n{e}")
            return

        # Reiniciar buffers y contadores
        for dq in self.plot_data:
            dq.clear()
        self.sample_count = 0
        self.lbl_counter.config(text="Muestras capturadas: 0")
        self.is_capturing = True

        # Enviar comando al STM32
        if self.is_connected and self.serial_port.is_open:
            self.serial_port.reset_input_buffer()
            if self.var_freq_mode.get() == "MANUAL":
                freq = self.var_freq_val.get().strip()
                cmd = f"START:{freq}\n".encode("ascii")
            else:
                cmd = b"START\n"
            self.serial_port.write(cmd)

        self.btn_start.config(state="disabled")
        self.chk_timestamp.config(state="disabled")
        self.btn_stop.config(state="normal")

    def _stop_capture(self):
        self.is_capturing = False
        if self.is_connected and self.serial_port and self.serial_port.is_open:
            try:
                self.serial_port.write(b"STOP\n")
            except Exception:
                pass

        if self.csv_file:
            self.csv_file.flush()
            self.csv_file.close()
            self.csv_file = None

        self.btn_start.config(state="normal" if self.is_connected else "disabled")
        self.chk_timestamp.config(state="normal")
        self.btn_stop.config(state="disabled")
        messagebox.showinfo("Captura finalizada", f"Se guardaron {self.sample_count} muestras correctamente.")

    def _parse_3_axes(self, line):
        """Extrae 3 valores numéricos tanto de '10,-20,980' como de 'X=10 mg Y=-20 mg Z=980 mg'."""
        numbers = re.findall(r"[-+]?\d*\.?\d+", line)
        if len(numbers) >= 3:
            return [float(numbers[0]), float(numbers[1]), float(numbers[2])]
        return None

    def _serial_reader_worker(self):
        while not self.stop_thread and self.serial_port and self.serial_port.is_open:
            try:
                if self.serial_port.in_waiting > 0:
                    raw_line = self.serial_port.readline()
                    line = raw_line.decode("ascii", errors="ignore").strip()
                    if line:
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                        self.data_queue.put((timestamp, line))
            except Exception:
                break

    def _update_gui_loop(self):
        updated = False
        include_ts = self.var_include_timestamp.get()

        while not self.data_queue.empty():
            timestamp, line = self.data_queue.get()
            axes_vals = self._parse_3_axes(line)

            if self.is_capturing and axes_vals is not None:
                row = ([timestamp] if include_ts else []) + axes_vals
                self.csv_writer.writerow(row)
                self.sample_count += 1
                self.lbl_counter.config(text=f"Muestras capturadas: {self.sample_count}")

                for i in range(3):
                    self.plot_data[i].append(axes_vals[i])
                updated = True

                if self.target_samples > 0 and self.sample_count >= self.target_samples:
                    self._stop_capture()
                    break

            console_msg = f"[{timestamp.split()[1]}] {line}" if include_ts else line
            self._append_console(console_msg)

        # Actualización rápida de líneas en Matplotlib
        if updated:
            for i in range(3):
                y_vals = list(self.plot_data[i])
                self.lines[i].set_data(range(len(y_vals)), y_vals)
            self.ax.relim()
            self.ax.autoscale_view(scalex=False, scaley=True)
            self.canvas.draw_idle()

        self.root.after(25, self._update_gui_loop)

    def _append_console(self, text):
        self.txt_console.config(state="normal")
        self.txt_console.insert("end", text + "\n")
        num_lines = int(self.txt_console.index("end-1c").split(".")[0])
        if num_lines > 200:
            self.txt_console.delete("1.0", "2.0")
        self.txt_console.see("end")
        self.txt_console.config(state="disabled")

if __name__ == "__main__":
    root = tk.Tk()
    app = SerialDAQApp(root)
    root.mainloop()
