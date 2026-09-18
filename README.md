# Plataforma de Diagnóstico Histopatológico con Deep Learning y Explicabilidad (XAI)

Sistema de soporte a la decisión diagnóstica clínica para la clasificación de biopsias histopatológicas de cáncer de mama (Benigno vs. Maligno) a partir del conjunto de datos **BreakHis**, implementando redes neuronales convolucionales residuales (**ResNet-18**) y explicabilidad visual mediante **Grad-CAM**.

---

## 📋 Características Principales

* **Pipeline de Datos:** Descarga, balanceo y partición estratificada (80% train / 20% val) con aumentos invariantes a rotaciones microscópicas.
* **Modelo Convolucional:** *Transfer Learning* y *Fine-Tuning* sobre bloques residuales de ResNet-18 con optimizador Adam y regularización.
* **Explicabilidad Clínica (XAI):** Generación de mapas de activación de clase Grad-CAM sobre la última capa convolucional (`layer4`) para justificar la toma de decisiones.
* **Interfaz de Usuario:** Plataforma web en **Streamlit** con inferencia interactiva, selector de umbrales clínicos y módulo de métricas experimentales.
* **Evaluación Formal:** Generación de matriz de confusión, sensibilidad clínica, especificidad y curvas ROC-AUC.

---

## 📁 Estructura del Repositorio

```text
TFG/
├── data/
│   ├── raw/                 # Muestras originales clasificadas por clase
│   └── processed/           # Conjuntos particionados (train / val)
├── models/
│   └── best_model.pth       # Checkpoint de pesos óptimos del modelo
├── reports/
│   └── figures/             # Gráficas de entrenamiento, matriz de confusión y ROC
├── scripts/
│   ├── prepare_dataset.py   # Partición de datos con semilla reproducible
│   ├── train.py             # Entrenamiento y guardado de curvas de aprendizaje
│   └── evaluate.py          # Cálculo de métricas clínicas y generación de figuras
├── src/
│   ├── dataset.py           # Dataloaders y transformaciones PyTorch
│   ├── model.py             # Inferencia y extracción de mapas Grad-CAM
│   ├── ui_components.py     # Componentes visuales y pestañas de Streamlit
│   └── utils.py             # Funciones auxiliares
├── app.py                   # Punto de entrada de la aplicación web
├── requirements.txt         # Dependencias fijadas del proyecto
└── README.md                # Documentación del sistema