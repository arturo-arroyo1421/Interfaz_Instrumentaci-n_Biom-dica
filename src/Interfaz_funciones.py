import asyncio
from datetime import datetime
import os
import sys
from bleak import BleakClient, BleakScanner
import numpy as np
import pandas as pd
from PyQt5 import QtWidgets, uic
from PyQt5.QtCore import Qt, QThread, pyqtSignal
import pyqtgraph as pg

from Procesamiento import clasificar_ventana_vivo, procesar_dataframe


class HiloSensorBLE(QThread):
    estado_conexion = pyqtSignal(bool, str)
    nuevo_dato = pyqtSignal(list)

    def __init__(self, mac='DD:70:A7:9C:C7:0F', nombre='WTSensor1'):
        super().__init__()
        self.mac = mac
        self.nombre = nombre
        self.conectado = False
        self.grabando = False
        self.datos_grabados = []
        self.buffer = bytearray()

    def run(self):
        self.conectado = True
        asyncio.run(self.ciclo_ble())

    async def ciclo_ble(self):
        UUID_DATOS = '0000ffe4-0000-1000-8000-00805f9a34fb'
        UUID_CMD = '0000ffe9-0000-1000-8000-00805f9a34fb'

        def callback_paquetes(_, data):
            self.buffer.extend(data)
            while len(self.buffer) >= 20:
                if self.buffer[0] == 0x55 and self.buffer[1] == 0x61:
                    pkt = self.buffer[:20]
                    del self.buffer[:20]
                    vals = np.frombuffer(pkt[2:14], dtype='<i2').astype(float)
                    acc = (vals[:3] / 32768.0) * 16.0
                    giro = (vals[3:6] / 32768.0) * 2000.0
                    muestra = list(acc) + list(giro)

                    if self.grabando:
                        self.datos_grabados.append(muestra)
                    self.nuevo_dato.emit(muestra)
                else:
                    del self.buffer[0]

        try:
            dispositivo = await BleakScanner.find_device_by_address(
                self.mac, timeout=6.0
            )
            if dispositivo is None:
                dispositivo = await BleakScanner.find_device_by_name(
                    self.nombre, timeout=6.0
                )

            if dispositivo is None:
                self.conectado = False
                self.estado_conexion.emit(
                    False,
                    f'No se encontró el sensor ({self.nombre} / {self.mac}). Verifica que esté encendido.',
                )
                return

            async with BleakClient(dispositivo, timeout=10.0) as client:
                # Configurar frecuencia de muestreo a 50 Hz
                await client.write_gatt_char(
                    UUID_CMD,
                    bytearray([0xFF, 0xAA, 0x69, 0x88, 0xB5]),
                    response=False,
                )
                await asyncio.sleep(0.1)
                await client.write_gatt_char(
                    UUID_CMD,
                    bytearray([0xFF, 0xAA, 0x03, 0x08, 0x00]),
                    response=False,
                )
                await asyncio.sleep(0.1)
                await client.write_gatt_char(
                    UUID_CMD,
                    bytearray([0xFF, 0xAA, 0x00, 0x00, 0x00]),
                    response=False,
                )

                await client.start_notify(UUID_DATOS, callback_paquetes)
                self.estado_conexion.emit(
                    True, f'Conectado correctamente a {self.nombre} (50 Hz).'
                )

                while self.conectado and client.is_connected:
                    await asyncio.sleep(0.05)

                if client.is_connected:
                    await client.stop_notify(UUID_DATOS)

        except Exception as e:
            self.conectado = False
            self.estado_conexion.emit(
                False, f'Error al conectar con el sensor:\n{str(e)}'
            )


class VentanaPrincipal(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        ruta_ui = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'interfaz_diseño.ui'
        )
        uic.loadUi(ruta_ui, self)

        # Respaldos por si alguna etiqueta opcional no está en interfaz.ui
        if not hasattr(self, 'lbl_estado_ble'):
            self.lbl_estado_ble = QtWidgets.QLabel(self)
            self.lbl_estado_ble.hide()
        if not hasattr(self, 'lbl_actividad_actual'):
            self.lbl_actividad_actual = QtWidgets.QLabel(self)
            self.lbl_actividad_actual.hide()
        if not hasattr(self, 'lbl_exactitud'):
            self.lbl_exactitud = QtWidgets.QLabel(self)
            self.lbl_exactitud.hide()

        # --- CONEXIONES MODO ARCHIVO CSV ---
        self.btn_cargar_csv.clicked.connect(self.cargar_csv)

        # --- CONEXIONES MODO SENSOR EN VIVO ---
        self.hilo_ble = None
        self.sensor_conectado = False
        self.ultimo_df_vivo = None
        self.proximo_inicio_ventana = 0
        self.contador_ventanas = 0

        self.btn_conectar.clicked.connect(self.alternar_conexion)
        self.btn_grabar.clicked.connect(self.iniciar_grabacion)
        self.btn_detener.clicked.connect(self.detener_grabacion)
        self.btn_guardar.clicked.connect(self.guardar_grabacion)
        self.btn_repetir.clicked.connect(self.repetir_grabacion)

        self.btn_grabar.setEnabled(False)
        self.btn_detener.setEnabled(False)
        self.btn_guardar.setEnabled(False)
        self.btn_repetir.setEnabled(False)

        # Encabezados de tabla en vivo (con nivel de confianza)
        self.tabla_vivo.setColumnCount(3)
        self.tabla_vivo.setHorizontalHeaderLabels(
            ['Ventana', 'Actividad Predicha', 'Confianza (%)']
        )

        # --- DOBLE GRÁFICA EN TIEMPO REAL CON BARRA DE LEYENDA ---
        layout_graf = QtWidgets.QVBoxLayout(self.widget_grafica)
        layout_graf.setContentsMargins(0, 0, 0, 0)
        layout_graf.setSpacing(4)

        barra_leyenda = QtWidgets.QHBoxLayout()
        barra_leyenda.setAlignment(Qt.AlignCenter)
        barra_leyenda.setSpacing(25)

        for texto, color in [
            ('━━  Eje X', '#FF4444'),
            ('━━  Eje Y', '#44FF44'),
            ('━━  Eje Z', '#4488FF'),
        ]:
            lbl = QtWidgets.QLabel(texto)
            lbl.setStyleSheet(
                f'color: {color}; font-weight: bold; font-size: 13px; '
                f'background-color: #1E1E1E; padding: 3px 10px; border-radius: 4px;'
            )
            barra_leyenda.addWidget(lbl)

        layout_graf.addLayout(barra_leyenda)

        self.graphics_widget = pg.GraphicsLayoutWidget()
        layout_graf.addWidget(self.graphics_widget)

        pen_x = pg.mkPen('#FF4444', width=1.8)
        pen_y = pg.mkPen('#44FF44', width=1.8)
        pen_z = pg.mkPen('#4488FF', width=1.8)

        # Panel superior: Acelerómetro (ax, ay, az)
        self.plot_acc = self.graphics_widget.addPlot(
            row=0, col=0, title='Acelerómetro (g)'
        )
        self.plot_acc.showGrid(x=True, y=True, alpha=0.3)
        self.curva_ax = self.plot_acc.plot(pen=pen_x)
        self.curva_ay = self.plot_acc.plot(pen=pen_y)
        self.curva_az = self.plot_acc.plot(pen=pen_z)

        # Panel inferior: Giroscopio (gx, gy, gz)
        self.plot_giro = self.graphics_widget.addPlot(
            row=1, col=0, title='Giroscopio (°/s)'
        )
        self.plot_giro.showGrid(x=True, y=True, alpha=0.3)
        self.plot_giro.setXLink(self.plot_acc)
        self.curva_gx = self.plot_giro.plot(pen=pen_x)
        self.curva_gy = self.plot_giro.plot(pen=pen_y)
        self.curva_gz = self.plot_giro.plot(pen=pen_z)

        self.buffers_grafica = [[] for _ in range(6)]

    # ================== ANÁLISIS DE ARCHIVO CSV ==================
    def cargar_csv(self):
        ruta, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Seleccionar CSV', '', 'CSV (*.csv)'
        )
        if not ruta:
            return
        df = pd.read_csv(ruta)

        if len(df) < 125:
            QtWidgets.QMessageBox.warning(
                self,
                'Archivo muy corto',
                f'El archivo tiene {len(df)} muestras. Se necesitan al menos 125 muestras (2.5 s).',
            )
            return

        # Reinicia estado de grabación previa en vivo para evitar confusiones
        self.ultimo_df_vivo = None
        self.btn_guardar.setEnabled(False)

        df_res, df_carac, exactitud = procesar_dataframe(df)

        # Tabla 1: Ventana, Actividad Predicha y Confianza (%)
        self.llenar_tabla(self.tabla_resultados, df_res)
        self.tabla_resultados.resizeColumnsToContents()

        # Tabla 2: Valor de las 10 características seleccionadas
        if hasattr(self, 'tabla_caracteristicas'):
            self.llenar_tabla(self.tabla_caracteristicas, df_carac)
            self.tabla_caracteristicas.resizeColumnsToContents()

        if exactitud is not None:
            self.lbl_exactitud.setText(f'Exactitud: {exactitud:.2f} %')
        else:
            self.lbl_exactitud.setText('Exactitud: N/A (sin etiquetas reales)')

    # ================== ADQUISICIÓN Y CLASIFICACIÓN EN VIVO ==================
    def limpiar_buffers_grafica(self):
        self.buffers_grafica = [[] for _ in range(6)]
        for curva in [
            self.curva_ax,
            self.curva_ay,
            self.curva_az,
            self.curva_gx,
            self.curva_gy,
            self.curva_gz,
        ]:
            curva.setData([])

    def alternar_conexion(self):
        if not self.sensor_conectado:
            self.btn_conectar.setEnabled(False)
            self.lbl_estado_ble.setText('Estado: Conectando...')
            self.limpiar_buffers_grafica()

            self.hilo_ble = HiloSensorBLE()
            self.hilo_ble.estado_conexion.connect(self.al_cambiar_estado_ble)
            self.hilo_ble.nuevo_dato.connect(self.procesar_muestra_vivo)
            self.hilo_ble.start()
        else:
            if self.hilo_ble is not None:
                self.hilo_ble.grabando = False
                self.hilo_ble.conectado = False
                self.hilo_ble.wait()

            self.sensor_conectado = False
            self.btn_conectar.setText('Conectar')
            self.lbl_estado_ble.setText('Estado: Desconectado')
            self.btn_grabar.setEnabled(False)
            self.btn_detener.setEnabled(False)
            QtWidgets.QMessageBox.information(
                self, 'Bluetooth', 'Sensor desconectado.'
            )

    def al_cambiar_estado_ble(self, exito, mensaje):
        self.btn_conectar.setEnabled(True)
        if exito:
            self.sensor_conectado = True
            self.btn_conectar.setText('Desconectar')
            self.lbl_estado_ble.setText('Estado: Conectado')
            self.btn_grabar.setEnabled(True)
            self.btn_detener.setEnabled(False)
            QtWidgets.QMessageBox.information(
                self, 'Conexión Exitosa', mensaje
            )
        else:
            self.sensor_conectado = False
            self.btn_conectar.setText('Conectar')
            self.lbl_estado_ble.setText('Estado: Error / Desconectado')
            self.btn_grabar.setEnabled(False)
            self.btn_detener.setEnabled(False)
            QtWidgets.QMessageBox.warning(self, 'Fallo de Conexión', mensaje)

    def iniciar_grabacion(self):
        if self.hilo_ble is not None and self.sensor_conectado:
            self.ultimo_df_vivo = None
            self.proximo_inicio_ventana = 0
            self.contador_ventanas = 0
            self.tabla_vivo.setRowCount(0)
            self.limpiar_buffers_grafica()
            self.lbl_exactitud.setText('Exactitud: N/A (modo en vivo)')

            self.hilo_ble.datos_grabados = []
            self.hilo_ble.grabando = True

            self.lbl_estado_ble.setText(
                'Estado: GRABANDO Y CLASIFICANDO EN VIVO...'
            )
            self.lbl_actividad_actual.setText(
                'Actividad actual: Recopilando primera ventana (2.5 s)...'
            )

            self.btn_grabar.setEnabled(False)
            self.btn_detener.setEnabled(True)
            self.btn_guardar.setEnabled(False)
            self.btn_repetir.setEnabled(False)

    def procesar_muestra_vivo(self, muestra):
        # 1. Actualizar gráficas de acelerómetro y giroscopio en tiempo real
        if self.hilo_ble is not None and (
            self.hilo_ble.grabando or self.ultimo_df_vivo is None
        ):
            for i in range(6):
                self.buffers_grafica[i].append(muestra[i])
                if len(self.buffers_grafica[i]) > 250:
                    self.buffers_grafica[i].pop(0)

            self.curva_ax.setData(self.buffers_grafica[0])
            self.curva_ay.setData(self.buffers_grafica[1])
            self.curva_az.setData(self.buffers_grafica[2])
            self.curva_gx.setData(self.buffers_grafica[3])
            self.curva_gy.setData(self.buffers_grafica[4])
            self.curva_gz.setData(self.buffers_grafica[5])

        # 2. Clasificación en tiempo real por ventanas de 125 muestras (paso 62)
        if self.hilo_ble is not None and self.hilo_ble.grabando:
            total = len(self.hilo_ble.datos_grabados)
            if total >= self.proximo_inicio_ventana + 125:
                inicio = self.proximo_inicio_ventana
                ventana = self.hilo_ble.datos_grabados[inicio : inicio + 125]
                self.proximo_inicio_ventana += 62

                actividad, confianza = clasificar_ventana_vivo(ventana)
                self.contador_ventanas += 1

                self.lbl_actividad_actual.setText(
                    f'Actividad actual: {actividad} ({confianza:.1f} %)'
                )

                fila = self.tabla_vivo.rowCount()
                self.tabla_vivo.insertRow(fila)
                self.tabla_vivo.setItem(
                    fila, 0, QtWidgets.QTableWidgetItem(str(self.contador_ventanas))
                )
                self.tabla_vivo.setItem(
                    fila, 1, QtWidgets.QTableWidgetItem(actividad)
                )
                self.tabla_vivo.setItem(
                    fila, 2, QtWidgets.QTableWidgetItem(f'{confianza:.1f} %')
                )
                self.tabla_vivo.scrollToBottom()

    def detener_grabacion(self):
        if self.hilo_ble is not None:
            self.hilo_ble.grabando = False
            self.lbl_estado_ble.setText(
                'Estado: Detenido (Elige Guardar o Repetir)'
            )

            self.btn_grabar.setEnabled(True)
            self.btn_detener.setEnabled(False)
            self.btn_repetir.setEnabled(True)

            datos = np.array(self.hilo_ble.datos_grabados)
            if len(datos) == 0:
                self.btn_guardar.setEnabled(False)
                QtWidgets.QMessageBox.warning(
                    self,
                    'Sin datos',
                    'No se capturaron muestras durante la grabación.',
                )
                return

            t = np.arange(len(datos)) / 50.0
            self.ultimo_df_vivo = pd.DataFrame(
                np.column_stack([t, datos]),
                columns=['t', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'],
            )
            self.btn_guardar.setEnabled(True)

            # También actualiza la tabla de 10 características con la captura grabada
            if len(datos) >= 125 and hasattr(self, 'tabla_caracteristicas'):
                _, df_carac_vivo, _ = procesar_dataframe(self.ultimo_df_vivo)
                self.llenar_tabla(self.tabla_caracteristicas, df_carac_vivo)
                self.tabla_caracteristicas.resizeColumnsToContents()

    def guardar_grabacion(self):
        if self.ultimo_df_vivo is None:
            return

        nombre_sugerido = f"grabacion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        ruta_guardar, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            'Guardar grabación como CSV',
            nombre_sugerido,
            'Archivos CSV (*.csv)',
        )
        if ruta_guardar:
            self.ultimo_df_vivo.to_csv(ruta_guardar, index=False)
            QtWidgets.QMessageBox.information(
                self,
                'Archivo guardado',
                f'Grabación guardada en:\n{ruta_guardar}',
            )

    def repetir_grabacion(self):
        self.ultimo_df_vivo = None
        self.tabla_vivo.setRowCount(0)
        if hasattr(self, 'tabla_caracteristicas'):
            self.tabla_caracteristicas.setRowCount(0)
        if self.hilo_ble is not None and self.sensor_conectado:
            self.iniciar_grabacion()
        else:
            self.btn_guardar.setEnabled(False)
            self.btn_repetir.setEnabled(False)

    def llenar_tabla(self, tabla_widget, df):
        tabla_widget.setRowCount(len(df))
        tabla_widget.setColumnCount(len(df.columns))
        tabla_widget.setHorizontalHeaderLabels(df.columns)
        for i in range(len(df)):
            for j in range(len(df.columns)):
                tabla_widget.setItem(
                    i, j, QtWidgets.QTableWidgetItem(str(df.iat[i, j]))
                )

    def closeEvent(self, event):
        if self.hilo_ble is not None and self.sensor_conectado:
            self.hilo_ble.grabando = False
            self.hilo_ble.conectado = False
            self.hilo_ble.wait()
        event.accept()


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec_())