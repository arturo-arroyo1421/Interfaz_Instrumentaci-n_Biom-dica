import asyncio
from datetime import datetime
import os
import sys
from bleak import BleakClient, BleakScanner
import numpy as np
import pandas as pd
from PyQt5 import QtWidgets, uic
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import QLineEdit, QMenu
import pyqtgraph as pg
from scipy.io import loadmat

from Procesamiento import clasificar_ventana_vivo, procesar_dataframe


# Hilo en segundo plano para conectar y leer el sensor Bluetooth sin trabar la ventana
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

        # Traduce los paquetes crudos del sensor a valores de aceleración y giroscopio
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
            # Busca primero por dirección MAC exacta
            dispositivo = await BleakScanner.find_device_by_address(
                self.mac, timeout=6.0
            )
            # Solo busca por nombre si sigue siendo el sensor por defecto
            if dispositivo is None and self.mac == 'DD:70:A7:9C:C7:0F':
                dispositivo = await BleakScanner.find_device_by_name(
                    self.nombre, timeout=6.0
                )

            if dispositivo is None:
                self.conectado = False
                self.estado_conexion.emit(
                    False,
                    f'No se encontró el sensor ({self.mac}). Verifica que esté encendido.',
                )
                return

            async with BleakClient(dispositivo, timeout=10.0) as client:
                # Configura el sensor a 50 datos por segundo (50 Hz)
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
                nombre_mostrado = dispositivo.name or self.mac
                self.estado_conexion.emit(
                    True, f'Conectado correctamente a {nombre_mostrado} [{self.mac}] (50 Hz).'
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


# Convierte un archivo .mat de MATLAB en un DataFrame estándar con ax, ay, az, gx, gy, gz
def leer_archivo_mat(ruta):
    mat = loadmat(ruta, squeeze_me=True)
    claves = {k.lower(): k for k in mat.keys() if not k.startswith('__')}
    ejes_req = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']

    # Caso 1: Cada eje está guardado como un vector separado (ax, ay, az, gx, gy, gz)
    if all(eje in claves for eje in ejes_req):
        vectores = {eje: np.asarray(mat[claves[eje]]).ravel() for eje in ejes_req}
        n = min(len(v) for v in vectores.values())
        datos = {eje: vectores[eje][:n] for eje in ejes_req}

        if 't' in claves:
            vec_t = np.asarray(mat[claves['t']]).ravel()
            if len(vec_t) >= n:
                datos['t'] = vec_t[:n]

        for nombre_etiq in ['actividad', 'activity', 'label', 'etiqueta']:
            if nombre_etiq in claves:
                raw_etiq = mat[claves[nombre_etiq]]
                if isinstance(raw_etiq, str):
                    datos['actividad'] = [raw_etiq.strip()] * n
                else:
                    arr_e = np.asarray(raw_etiq)
                    if arr_e.ndim == 0:
                        datos['actividad'] = [str(arr_e.item()).strip()] * n
                    elif arr_e.dtype.kind in ('U', 'S') and arr_e.ndim == 2:
                        filas = [''.join(fila).strip() for fila in arr_e]
                        datos['actividad'] = (
                            filas[:n] if len(filas) >= n else [filas[0]] * n
                        )
                    else:
                        etiq = arr_e.ravel()
                        if len(etiq) == 1:
                            datos['actividad'] = [str(etiq[0]).strip()] * n
                        elif len(etiq) >= n:
                            datos['actividad'] = [str(x).strip() for x in etiq[:n]]
                break

        return pd.DataFrame(datos)

    # Caso 2: Los datos están dentro de una matriz Nx6 o Nx7
    for k_orig in claves.values():
        arr = np.asarray(mat[k_orig])
        if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
            if arr.shape[1] in (6, 7):
                cols = ejes_req if arr.shape[1] == 6 else ['t'] + ejes_req
                return pd.DataFrame(arr, columns=cols)
            if arr.shape[0] in (6, 7) and arr.shape[1] > 7:
                arr = arr.T
                cols = ejes_req if arr.shape[1] == 6 else ['t'] + ejes_req
                return pd.DataFrame(arr, columns=cols)

    raise ValueError(
        'El archivo .mat debe contener los vectores ax, ay, az, gx, gy, gz o una matriz de 6/7 columnas.'
    )


# Ventana principal de la aplicación
class VentanaPrincipal(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        base_dir = os.path.dirname(os.path.abspath(__file__))
        uic.loadUi(os.path.join(base_dir, 'interfaz_diseño.ui'), self)

        dir_recursos = os.path.join(base_dir, 'recursos')

        # Asignar banners / logos (QLabel)
        self.label_3.setPixmap(QPixmap(os.path.join(dir_recursos, 'fondo_barra.png')))
        self.label_4.setPixmap(QPixmap(os.path.join(dir_recursos, 'Logo_FC_Blanco_sin_fondo.png')))
        self.label_5.setPixmap(QPixmap(os.path.join(dir_recursos, 'Titulo_blanco_sin_fondo.png')))
        self.label_6.setPixmap(QPixmap(os.path.join(dir_recursos, 'fondo_barra.png')))
        self.label_7.setPixmap(QPixmap(os.path.join(dir_recursos, 'Arturo_Arroyo_Nunez_blanco_sin_fondo.png')))
        self.label_8.setPixmap(QPixmap(os.path.join(dir_recursos, 'Instrumentacion_Biomedica_blanco_sin_fondo.png')))

        # Asignar íconos de botones (QPushButton)
        self.btn_conectar.setIcon(QIcon(os.path.join(dir_recursos, 'conectar.png')))
        self.btn_grabar.setIcon(QIcon(os.path.join(dir_recursos, 'grabar.png')))
        self.btn_detener.setIcon(QIcon(os.path.join(dir_recursos, 'detener.png')))
        self.btn_guardar.setIcon(QIcon(os.path.join(dir_recursos, 'guardar.png')))
        self.btn_repetir.setIcon(QIcon(os.path.join(dir_recursos, 'repetir.png')))
        self.btn_cargar_csv.setIcon(QIcon(os.path.join(dir_recursos, 'cargar_archivo.png')))

        if not hasattr(self, 'lbl_estado_ble'):
            self.lbl_estado_ble = QtWidgets.QLabel(self)
            self.lbl_estado_ble.hide()
        if not hasattr(self, 'lbl_actividad_actual'):
            self.lbl_actividad_actual = QtWidgets.QLabel(self)
            self.lbl_actividad_actual.hide()
        if not hasattr(self, 'lbl_exactitud'):
            self.lbl_exactitud = QtWidgets.QLabel(self)
            self.lbl_exactitud.hide()

        # Dirección MAC activa por defecto
        self.mac_sensor = 'DD:70:A7:9C:C7:0F'

        # Cuadro de texto integrado sobre la interfaz para cambiar la dirección MAC
        self.input_mac = QLineEdit(self)
        self.input_mac.setPlaceholderText('Ej. AA:BB:CC:11:22:33 (Enter para conectar)')
        self.input_mac.setStyleSheet("""
            QLineEdit {
                background-color: #ffffff;
                color: #1e293b;
                border: 2px solid #0284c7;
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 12px;
                font-weight: bold;
            }
        """)
        self.input_mac.hide()
        self.input_mac.returnPressed.connect(self.confirmar_nueva_mac)

        # Conecta cada botón con su función correspondiente
        self.btn_cargar_csv.clicked.connect(self.cargar_csv)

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

        # Configura la tabla en vivo para que ocupe todo el ancho disponible
        self.tabla_vivo.setColumnCount(3)
        self.tabla_vivo.setHorizontalHeaderLabels(
            ['Ventana', 'Actividad Predicha', 'Confianza (%)']
        )
        self.tabla_vivo.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch
        )
        self.tabla_vivo.verticalHeader().setVisible(False)

        # Configura el ajuste de ancho de las tablas del Modo A
        self.tabla_resultados.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch
        )
        if hasattr(self, 'tabla_caracteristicas'):
            self.tabla_caracteristicas.horizontalHeader().setSectionResizeMode(
                QtWidgets.QHeaderView.ResizeToContents
            )

        # Crea las dos gráficas en tiempo real (Acelerómetro y Giroscopio)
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

        self.plot_acc = self.graphics_widget.addPlot(
            row=0, col=0, title='Acelerómetro (g)'
        )
        self.plot_acc.showGrid(x=True, y=True, alpha=0.3)
        self.curva_ax = self.plot_acc.plot(pen=pen_x)
        self.curva_ay = self.plot_acc.plot(pen=pen_y)
        self.curva_az = self.plot_acc.plot(pen=pen_z)

        self.plot_giro = self.graphics_widget.addPlot(
            row=1, col=0, title='Giroscopio (°/s)'
        )
        self.plot_giro.showGrid(x=True, y=True, alpha=0.3)
        self.plot_giro.setXLink(self.plot_acc)
        self.curva_gx = self.plot_giro.plot(pen=pen_x)
        self.curva_gy = self.plot_giro.plot(pen=pen_y)
        self.curva_gz = self.plot_giro.plot(pen=pen_z)

        self.buffers_grafica = [[] for _ in range(6)]

    # Modo A: Exclusivo al seleccionar un archivo .csv o .mat
    def cargar_csv(self):
        ruta, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            'Seleccionar archivo de datos',
            '',
            'Archivos de datos (*.csv *.mat);;CSV (*.csv);;MATLAB (*.mat)',
        )
        if not ruta:
            return

        try:
            if ruta.lower().endswith('.mat'):
                df = leer_archivo_mat(ruta)
            else:
                df = pd.read_csv(ruta)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                'Error al leer archivo',
                f'No se pudo cargar el archivo seleccionado:\n{str(e)}',
            )
            return

        if len(df) < 125:
            QtWidgets.QMessageBox.warning(
                self,
                'Archivo muy corto',
                f'El archivo tiene {len(df)} muestras. Se necesitan al menos 125 muestras (2.5 s).',
            )
            return

        try:
            df_res, df_carac, exactitud = procesar_dataframe(df)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                'Error de procesamiento',
                f'Ocurrió un problema al procesar las señales:\n{str(e)}',
            )
            return

        self.llenar_tabla(self.tabla_resultados, df_res)

        if hasattr(self, 'tabla_caracteristicas'):
            self.llenar_tabla(self.tabla_caracteristicas, df_carac)
            self.tabla_caracteristicas.resizeColumnsToContents()

        if exactitud is not None:
            self.lbl_exactitud.setText(f'Exactitud: {exactitud:.2f} %')
        else:
            self.lbl_exactitud.setText('Exactitud: N/A (sin etiquetas reales)')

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

    # Muestra menú para conectar al sensor actual o escribir uno nuevo en la interfaz
    def alternar_conexion(self):
        if not self.sensor_conectado:
            if self.input_mac.isVisible():
                self.input_mac.hide()
                return

            menu = QMenu(self)
            accion_actual = menu.addAction(
                f'Conectar a sensor actual ({self.mac_sensor})'
            )
            accion_nuevo = menu.addAction(
                f'Elegir otro sensor -- ({self.mac_sensor})'
            )

            pos_menu = self.btn_conectar.mapToGlobal(
                self.btn_conectar.rect().bottomLeft()
            )
            seleccion = menu.exec_(pos_menu)

            if seleccion == accion_actual:
                self.iniciar_conexion_ble(self.mac_sensor)
            elif seleccion == accion_nuevo:
                pos_btn = self.btn_conectar.mapTo(
                    self, self.btn_conectar.rect().bottomLeft()
                )
                self.input_mac.setGeometry(pos_btn.x(), pos_btn.y() + 4, 240, 30)
                self.input_mac.setText(self.mac_sensor)
                self.input_mac.selectAll()
                self.input_mac.raise_()
                self.input_mac.show()
                self.input_mac.setFocus()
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

    def confirmar_nueva_mac(self):
        nueva_mac = self.input_mac.text().strip().upper()
        if nueva_mac:
            self.mac_sensor = nueva_mac
            self.input_mac.hide()
            self.iniciar_conexion_ble(self.mac_sensor)

    def iniciar_conexion_ble(self, direccion_mac):
        self.btn_conectar.setEnabled(False)
        self.lbl_estado_ble.setText(f'Estado: Conectando...')
        self.limpiar_buffers_grafica()

        self.hilo_ble = HiloSensorBLE(mac=direccion_mac)
        self.hilo_ble.estado_conexion.connect(self.al_cambiar_estado_ble)
        self.hilo_ble.nuevo_dato.connect(self.procesar_muestra_vivo)
        self.hilo_ble.start()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.input_mac.isVisible():
            self.input_mac.hide()
        super().keyPressEvent(event)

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
            self.lbl_estado_ble.setText('Estado:Error/Desconectado')
            self.btn_grabar.setEnabled(False)
            self.btn_detener.setEnabled(False)
            QtWidgets.QMessageBox.warning(self, 'Fallo de Conexión', mensaje)

    # Inicia una grabación limpia en tiempo real (Modos B y C)
    def iniciar_grabacion(self):
        if self.hilo_ble is not None and self.sensor_conectado:
            self.ultimo_df_vivo = None
            self.proximo_inicio_ventana = 0
            self.contador_ventanas = 0
            self.tabla_vivo.setRowCount(0)
            self.limpiar_buffers_grafica()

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

    # Modos B y C: Dibuja cada muestra en vivo y clasifica cada ventana de 2.5 s
    def procesar_muestra_vivo(self, muestra):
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

    # Detiene la captura en vivo sin modificar las tablas del Modo A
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

    # Guarda los datos capturados en un archivo CSV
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

    # Reinicia únicamente el Modo B/C sin tocar el Modo A
    def repetir_grabacion(self):
        self.ultimo_df_vivo = None
        self.tabla_vivo.setRowCount(0)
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

    # Desconecta el sensor automáticamente al cerrar la ventana
    def closeEvent(self, event):
        if self.hilo_ble is not None and self.sensor_conectado:
            self.hilo_ble.grabando = False
            self.hilo_ble.conectado = False
            self.hilo_ble.wait()
        event.accept()


# Punto de inicio que abre la aplicación
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec_())