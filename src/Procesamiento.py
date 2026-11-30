import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

import os
RUTA_ACTUAL = os.path.dirname(os.path.abspath(__file__))
PAQUETE = joblib.load(os.path.join(RUTA_ACTUAL, 'Modelo.pkl'))


def extraer_caracteristicas_ventanas(datos_filt, tam_v=125, paso=62):
    """Calcula directamente las 10 características seleccionadas por ventana."""
    filas = []
    n_muestras = len(datos_filt)

    for inicio in range(0, n_muestras - tam_v + 1, paso):
        v = datos_filt[inicio : inicio + tam_v]
        ax, ay, az = v[:, 0], v[:, 1], v[:, 2]
        gx, gy, gz = v[:, 3], v[:, 4], v[:, 5]

        # Magnitudes vectoriales
        a_mag = np.sqrt(ax**2 + ay**2 + az**2)
        g_mag = np.sqrt(gx**2 + gy**2 + gz**2)

        fila = {
            'g_mag_media': np.mean(g_mag),
            'ay_min': np.min(ay),
            'g_mag_min': np.min(g_mag),
            'a_mag_min': np.min(a_mag),
            'ay_max': np.max(ay),
            'gz_rango': np.max(gz) - np.min(gz),
            'gy_min': np.min(gy),
            'gx_min': np.min(gx),
            'gx_desv': np.std(gx, ddof=1),
            'ay_rms': np.sqrt(np.mean(ay**2)),
        }
        filas.append(fila)

    return pd.DataFrame(filas)


def procesar_dataframe(df):
    """Recibe un DataFrame con [ax, ay, az, gx, gy, gz] (y opcionalmente 'actividad')

    y devuelve: (tabla_predicciones_con_confianza, tabla_10_caracteristicas, exactitud).
    """
    datos = df[['ax', 'ay', 'az', 'gx', 'gy', 'gz']].values.copy()

    # 1. Calibración estática
    cal = PAQUETE['calibracion']
    datos[:, :3] *= cal['escala_acc']
    datos[:, 3:] -= np.array(cal['offset_giro'])

    # 2. Filtro Butterworth pasa-bajas (fs=50 Hz, fc=15 Hz, orden=4)
    b, a = butter(4, 15 / (50 / 2), btype='low')
    datos_filt = filtfilt(b, a, datos, axis=0)

    # 3. Extracción de las 10 características por ventana
    df_carac = extraer_caracteristicas_ventanas(datos_filt)
    columnas_10 = PAQUETE['columnas_sel']
    df_carac_10 = df_carac[columnas_10].copy()

    # 4. Escalar para clasificar
    X = df_carac_10.copy()
    if PAQUETE['scaler'] is not None:
        X = PAQUETE['scaler'].transform(X)

    # 5. Predicción y nivel de confianza por ventana
    modelo = PAQUETE['modelo']
    predicciones = modelo.predict(X)
    probabilidades = modelo.predict_proba(X)
    confianzas = np.max(probabilidades, axis=1) * 100.0

    num_ventanas = np.arange(1, len(predicciones) + 1)

    # Tabla 1: Predicciones y nivel de confianza
    tabla_res = pd.DataFrame({
        'Ventana': num_ventanas,
        'Actividad Predicha': predicciones,
        'Confianza (%)': [f'{c:.1f} %' for c in confianzas],
    })

    # Tabla 2: Valores físicos de las 10 características (con columna de Ventana)
    tabla_carac = df_carac_10.round(4)
    tabla_carac.insert(0, 'Ventana', num_ventanas)

    # 6. Calcular exactitud si existen etiquetas reales
    exactitud = None
    if 'actividad' in df.columns:
        tam_v, paso = 125, 62
        etiquetas_reales = []
        y_serie = df['actividad']
        for inicio in range(0, len(y_serie) - tam_v + 1, paso):
            etiquetas_reales.append(y_serie.iloc[inicio : inicio + tam_v].mode()[0])
        n = min(len(etiquetas_reales), len(predicciones))
        if n > 0:
            exactitud = (np.array(etiquetas_reales[:n]) == predicciones[:n]).mean() * 100

    return tabla_res, tabla_carac, exactitud


def clasificar_ventana_vivo(ventana_cruda):
    """Recibe una matriz de 125x6 en tiempo real y devuelve (etiqueta, confianza_porcentaje)."""
    datos = np.array(ventana_cruda, dtype=float).copy()

    cal = PAQUETE['calibracion']
    datos[:, :3] *= cal['escala_acc']
    datos[:, 3:] -= np.array(cal['offset_giro'])

    b, a = butter(4, 15 / (50 / 2), btype='low')
    datos_filt = filtfilt(b, a, datos, axis=0)

    df_carac = extraer_caracteristicas_ventanas(
        datos_filt, tam_v=125, paso=125
    )

    X = df_carac[PAQUETE['columnas_sel']]
    if PAQUETE['scaler'] is not None:
        X = PAQUETE['scaler'].transform(X)

    modelo = PAQUETE['modelo']
    etiqueta = str(modelo.predict(X)[0])
    probabilidades = modelo.predict_proba(X)[0]
    confianza = float(np.max(probabilidades) * 100.0)

    return etiqueta, confianza