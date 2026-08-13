import streamlit as st
from PIL import Image

# 1. Importamos nuestros componentes visuales modulares
from src.ui_components import (
    configurar_cabecera,
    renderizar_panel_lateral,
    mostrar_ficha_tecnica_imagen,
    mostrar_resultados_clasificacion
)

# 2. Importamos el clasificador de PyTorch
from src.model import ClasificadorPyTorch

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="TFG - Clasificación por IA",
    page_icon="🧠",
    layout="wide"
)

# --- CARGA DEL MODELO EN CACHÉ ---
@st.cache_resource
def cargar_modelo():
    """
    Carga e instancia el modelo de PyTorch en memoria una sola vez.
    Esto evita recargar la red neuronal en cada clic del usuario.
    """
    return ClasificadorPyTorch()

def ejecutar_inferencia_real(imagen_pil):
    """Llama al motor de PyTorch para procesar la imagen subida."""
    modelo = cargar_modelo()
    resultado = modelo.predecir(imagen_pil, top_k=3)
    return resultado

# --- FLUJO PRINCIPAL DE LA APLICACIÓN ---
def main():
    # Renderizar componentes de interfaz
    configurar_cabecera()
    umbral, mostrar_top3 = renderizar_panel_lateral()

    # Pestañas de trabajo
    tab_analisis, tab_info = st.tabs(["🔍 Análisis de Muestras", "📐 Documentación Técnica"])

    with tab_analisis:
        st.subheader("1. Selección de Imagen")
        archivo_subido = st.file_uploader(
            "Carga una imagen en formato PNG, JPG o JPEG", 
            type=["png", "jpg", "jpeg"]
        )

        if archivo_subido is not None:
            # Cargar imagen con PIL
            imagen_pil = Image.open(archivo_subido)
            
            col_visor, col_datos = st.columns([1.2, 1])
            
            with col_visor:
                st.image(imagen_pil, caption=f"Muestra: {archivo_subido.name}", use_container_width=True)
                
            with col_datos:
                mostrar_ficha_tecnica_imagen(imagen_pil, archivo_subido.name)
                st.write("")
                btn_procesar = st.button("🚀 Analizar Muestra con PyTorch", type="primary", use_container_width=True)

            if btn_procesar:
                st.divider()
                st.subheader("2. Resultados del Diagnóstico")
                
                with st.spinner("Procesando imagen a través de la red neuronal PyTorch (ResNet-18)..."):
                    resultado = ejecutar_inferencia_real(imagen_pil)
                    
                mostrar_resultados_clasificacion(resultado, umbral, mostrar_top3)
        else:
            st.info("👋 Por favor, sube un archivo de imagen en el selector superior para comenzar la evaluación.")

    with tab_info:
        st.subheader("Especificaciones de la Red Neuronal")
        st.markdown("""
        * **Framework Backend:** PyTorch (Torchvision).
        * **Arquitectura:** ResNet-18 (Residual Neural Network de 18 capas).
        * **Pesos Preentrenados:** ImageNet (DEFAULT weights).
        * **Preprocesamiento:** Redimensionado a `224x224` px, conversión a Tensor y normalización con medias/desviaciones estándar estándar de ImageNet.
        """)

if __name__ == "__main__":
    main()