# Introducción
En este repositorio están los archivos empleados para utilizar los modelos semi-Markov ocultos (HSMM - Hidden Semi-Markov Models) en el reconocimiento de la actividad humana.


# Librerías necesarias:
- python 3.14.5
- numpy 2.5.4
- scipy 1.17.1
- scikit-learn 1.9.0
- cpython 3.14.6
- cxx-compiler 1.11.0
- cython 0.29.37
- hsmmlearn 0.1.0 ([enlace GitHub](https://github.com/jvkersch/hsmmlearn))
- matplotlib 3.11.2
- matplotlib-inline 0.2.2
- json
- re
- dataclasses
- pathlib
- pickle


# Organización del código:
En este trabajo, tenemos varios apartados:

**IMPORTANTE: En el repositorio principal deben de estar los archivos de la librería hsmmlearn tras haber sido descargadas.**

- En el repositorio principal tenemos:
  - archivos y repositorios de la librería hsmmlearn.

  - repositorio "transformacion_dataset" tenemos los archivos para transformar los datos para poder utilizar la librería hsmm.
    - dataset: repositorio que contiene los datos a transformar. En nuestro caso son los datos de "Smartphone-Based Recognition of Human Activities and Postural Transitions" que obtenemos en el [enlace](https://doi.org/10.24432/C54G7M).
    - hapt_raw_transform.py: archivo para extraer las secuencias de entrenamiento y de prueba a partir de los datos en crudo.
    - hapt_feature_transform.py: archivo para extraer secuencias de características para entrenamiento y prueba a partir de las secuencias creadas por `hapt_raw_transform.py`.
    - hapt_scalar_transform.py: archivo para extraer escalares para entrenamiento y prueba a partir de las secuencias de características creadas por `hapt_feature_transform.py`.

  - hapt_hsmm_model.ipynb: archivo para sacar los modelos hsmm entrenados con el conjunto de entrenamiento y probados con el conjunto de prueba a partir de las secuencias de escalares creadas por `hapt_scalar_transform.py`.
  - hapt_hsmm_model__metrics.ipynb: archivo para sacar las métricas de los modelos hsmm entrenados creados por `hapt_hsmm_model.ipynb`.


# Pasos a seguir para la ejecución:
En dataset:
Ejecutar hapt_raw_transform.py
Al ejecutar, se dará como resultado el archivo "".

Ejecutar hapt_feature_transform.py


Ejecutar hapt_scalar_transform.py

Se sacan los archivos a la carpeta.

Ejecutar hapt_hsmm_model.ipynb







