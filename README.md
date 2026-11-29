# Interfaz Gráfica para la Clasificación y Adquisición de ADVs con Sensores Inerciales

En este proyecto, el objetivo fue crear una interfaz amigable con el usuario para probar un modelo de inteligencia artificial enfocado en la clasificación de tres Actividades de la Vida Diaria (ADVs) mediante un sensor inercial (IMU WitMotion WT9011DCL):

- **Estar de Pie**
- **Caminar**
- **Sentarse / Levantarse**

---

## Estructura del Repositorio

En la carpeta de código fuente (`src/`) se encuentran los siguientes archivos:

- **`Interfaz_funciones.py`**: Código principal que abre la ventana, controla los botones, conecta el sensor por Bluetooth y actualiza las gráficas y tablas.
- **`Procesamiento.py`**: Filtra las señales del sensor, extrae las características y realiza la predicción de la actividad usando el modelo entrenado.
- **`interfaz_diseño.ui`**: Archivo de diseño visual con la distribución de botones, gráficas y tablas de la ventana.
- **`Modelo.pkl`**: Archivo que guarda el modelo de inteligencia artificial ya entrenado junto con los parámetros de calibración.
- **`proyecto_avd.ipynb`**: Notebook con el procedimiento completo donde se procesaron los datos y se entrenó el modelo.

Adicionalmente, la carpeta **`datos_prueba/`** incluye archivos `.csv` de ejemplo (`captura_vivo.csv`) para probar el funcionamiento de la interfaz sin necesidad de tener el sensor conectado.

---

## Modos de Operación de la Interfaz

La aplicación integra tres modos de trabajo dentro de una misma ventana:

- **Modo A (Clasificación Offline desde Archivo):** Permite cargar grabaciones previas en formato `.csv`, procesarlas por ventanas y mostrar la actividad predicha junto con su porcentaje de confianza.
- **Modo B (Adquisición y Visualización en Tiempo Real):** Conecta el sensor WT9011DCL por Bluetooth para adquirir, graficar en vivo los 3 ejes ($X, Y, Z$) del acelerómetro ($g$) y giroscopio ($^\circ/\text{s}$), y guardar los datos crudos.
- **Modo C (Clasificación en Tiempo Real):** Evalúa de forma continua las señales durante la grabación en vivo, mostrando la actividad actual y el historial por ventana con su nivel de confianza.

---

## Paqueterías y Dependencias Necesarias

Para ejecutar el proyecto se requiere **Python 3.11 o superior** y las siguientes librerías:

- `PyQt5` (interfaz gráfica de usuario)
- `pyqtgraph` (visualización de señales en tiempo real)
- `bleak` (comunicación Bluetooth Low Energy con el sensor WT9011DCL)
- `numpy` y `pandas` (manejo de datos, arreglos y archivos CSV)
- `scipy` (filtrado digital de señales)
- `scikit-learn` y `joblib` (clasificación y carga de `Modelo.pkl`)

Puedes instalar todas las dependencias ejecutando:

```bash
pip install -r requirements.txt