# Interfaz Gráfica para la Clasificación y Adquisición de ADVs con Sensores Inerciales

En este proyecto, el objetivo fue crear una interfaz amigable con el usuario para probar un modelo de inteligencia artificial enfocado en la clasificación de tres actividades cotidianas (ADVs) mediante un sensor inercial (WT9011DCL):

- **Estar de Pie**
- **Caminar**
- **Sentarse / Levantarse**

---

## Guía Paso a Paso para Ejecutar y Usar el Proyecto

### Paso 1: Descargar los archivos del repositorio
Abre una terminal en tu computadora y clona este proyecto ejecutando:

    git clone [https://github.com/arturo-arroyo1421/Interfaz_Instrumentaci-n_Biom-dica.git](https://github.com/arturo-arroyo1421/Interfaz_Instrumentaci-n_Biom-dica.git)
    cd Interfaz_Instrumentaci-n_Biom-dica

---

### Paso 2: Ubicar los archivos descargados
Una vez descargado el proyecto, verás dos carpetas principales:

1. **Carpeta `src/` (Código fuente y modelo):**
   - **`Interfaz_funciones.py`**: Código principal que abre la ventana, controla los botones, conecta el sensor por Bluetooth y actualiza las gráficas y tablas.
   - **`Procesamiento.py`**: Filtra las señales del sensor, extrae las características y realiza la predicción de la actividad usando el modelo entrenado.
   - **`interfaz_diseño.ui`**: Archivo de diseño visual con la distribución de botones, gráficas y tablas de la ventana.
   - **`Modelo.pkl`**: Archivo que guarda el modelo de inteligencia artificial ya entrenado junto con los parámetros de calibración.
   - **`proyecto_avd.ipynb`**: Notebook con el procedimiento completo donde se procesaron los datos y se entrenó el modelo.
2. **Carpeta `datos_prueba/`:**

---

### Paso 3: Instalar las paqueterías necesarias
Asegúrate de tener **Python 3.11 o superior** e instala las librerías que necesita el programa (`PyQt5`, `pyqtgraph`, `bleak`, `numpy`, `pandas`, `scipy`, `scikit-learn` y `joblib`) ejecutando en la terminal:

    pip install -r requirements.txt


---
## Consideración importante y recordatorio
1. Crear e iniciar un entorno virtual (Python 3.11 recomendado):
   `python -m venv .venv`
   `.\.venv\Scripts\activate`
2. Instalar dependencias:
   `pip install -r requirements.txt`
3. Ejecutar la interfaz:
   `python src/Interfaz_funciones.py`

### Paso 4: Ejecutar la interfaz gráfica
En la terminal, entra a la carpeta `src` y corre el archivo principal:

    cd src
    python Interfaz_funciones.py

> **¿Qué hacer si aparece un error al cargar `Modelo.pkl`?**
> Abre el notebook `proyecto_avd.ipynb`, ejecuta todas sus celdas de principio a fin para que se vuelva a guardar `Modelo.pkl` con tus versiones instaladas y vuelve a correr `python Interfaz_funciones.py`.

---

### Paso 5: Usar los tres modos dentro de la ventana

![Vista principal de la interfaz](Captura_interfaz.png)

La interfaz cuenta con **tres modos de funcionamiento** (Modo A en la parte inferior; Modos B y C en la parte superior):

#### Opción 5.1 — Usar el Modo A (Clasificar un archivo `.csv` ya grabado)
1. Ve a la parte inferior izquierda de la ventana y haz clic en **"Cargar Archivo (.csv)"**.
2. Selecciona un archivo de datos (por ejemplo, `datos_prueba/captura_vivo.csv`).
3. En las dos tablas inferiores aparecerán las características extraídas y la actividad predicha con su porcentaje de confianza para cada ventana.

#### Opción 5.2 — Usar los Modos B y C (Grabar y clasificar en tiempo real con el sensor)
1. **Colocar el sensor:** Enciende el sensor WT9011DCL y colócalo en la **pierna derecha** (a la altura del bolsillo) con la **conexión de carga apuntando hacia el techo**.
2. **Conectar:** Presiona el botón **"Conectar"** en la esquina superior izquierda. La etiqueta contigua te indicará si la conexión Bluetooth fue exitosa o si hubo algún error.
3. **Grabar y ver resultados en vivo:**
   - Presiona **"Grabar"** para iniciar. Se mostrarán dos gráficas en tiempo real (**Acelerómetro** y **Giroscopio**) con sus tres ejes (`Eje X` rojo, `Eje Y` verde, `Eje Z` azul).
   - Al mismo tiempo, en la tabla de la derecha aparecerán la predicción en tiempo real con su nivel de confianza y la actividad actual.
4. **Detener, repetir o guardar:**
   - Usa **"Detener"** para finalizar la grabación o **"Repetir"** para volver a capturar desde cero.
   - Usa **"Guardar"** para exportar la última grabación como archivo `.csv` en la carpeta que desees y analizarla después con el **Modo A**.
