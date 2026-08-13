import streamlit as st
from PIL import Image
import time

# Importamos nuestros propios componentes modulares desde la carpeta src/
from src.ui_components import (
    configurar_cabecera,
    renderizar_panel_lateral,
    mostrar_ficha_tecnica_imagen,
    mostrar_resultados_clasificacion
)

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="TFG - Clasificación de Imágenes",
    page_icon="🧠",
    layout="wide"
)

# --- SIMULACIÓN TEMPORAL DE INFERENCIA ---
def ejecutar_inferencia_prueba(imagen):
    """
    Función temporal para simular la ejecución de la red neuronal.
    En fases posteriores sustituiremos este bloque por la carga del modelo PyTorch.
    """
    barra_progreso = st.progress(0, text="Iniciando pipeline...")
    time.sleep(0.3)
    barra_progreso.progress(50, text="Normalizando tensor de entrada...")
    time.sleep(0.4)
    barra_progreso.progress(100, text="Predicción completada.")
    time.sleep(0.2)
    barra_progreso.empty()
    
    return {
        "clase_principal": "Clase A (Detectada)",
        "confianza": 0.942,
        "detalles": "Extracción de características completada en las capas convolucionales finales.",
        "top_predicciones": {
            "Clase A (Detectada)": 94.2,
            "Clase B (Secundaria)": 4.3,
            "Clase C (Residual)": 1.5
        }
    }

# --- FLUJO PRINCIPAL DE LA APLICACIÓN ---
def main():
    # 1. Renderizar cabecera y panel lateral
    configurar_cabecera()
    umbral, mostrar_top3 = renderizar_panel_lateral()

    # 2. Pestañas de la aplicación
    tab_analisis, tab_info = st.tabs(["🔍 Análisis de Muestras", "📐 Documentación Técnica"])

    with tab_analisis:
        st.subheader("1. Selección de Imagen")
        archivo_subido = st.file_uploader(
            "Carga una imagen en formato PNG o JPG", 
            type=["png", "jpg", "jpeg"]
        )

        if archivo_subido is not None:
            imagen_pil = Image.open(archivo_subido)
            
            col_visor, col_datos = st.columns([1.2, 1])
            
            with col_visor:
                st.image(imagen_pil, caption=f"Muestra: {archivo_subido.name}", use_container_width=True)
                
            with col_datos:
                mostrar_ficha_tecnica_imagen(imagen_pil, archivo_subido.name)
                st.write("")
                btn_procesar = st.button("🚀 Analizar Muestra con IA", type="primary", use_container_width=True)

            if btn_procesar:
                st.divider()
                st.subheader("2. Resultados del Diagnóstico")
                
                resultado = ejecutar_inferencia_prueba(imagen_pil)
                mostrar_resultados_clasificacion(resultado, umbral, mostrar_top3)
        else:
            st.info("👋 Sube una archivo de imagen arriba para comenzar la evaluación.")

    with tab_info:
        st.subheader("Especificaciones de la Red Neuronal")
        st.markdown("""
        * **Arquitectura:** Red Neuronal Convolucional (CNN) / Transfer Learning.
        * **Preprocesamiento:** Redimensionado a `224x224` píxeles y normalización según ImageNet.
        * **Framework Backend:** PyTorch.
        """)

if __name__ == "__main__":
    main()