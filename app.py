import os
import streamlit as st
from PIL import Image
from src.model import DiagnosticoOncologicoModel
from src.ui_components import (
    configurar_cabecera,
    renderizar_panel_lateral,
    mostrar_ficha_tecnica,
    mostrar_diagnostico,
    mostrar_pestana_metricas,
    mostrar_pestana_metodologia
)

# Configuración básica de Streamlit
st.set_page_config(
    page_title="Sistema de Diagnóstico Histopatológico - TFG",
    page_icon="🔬",
    layout="wide"
)

# Rutas de artefactos
MODEL_PATH = os.path.join("models", "best_model.pth")

# Gestión del estado de sesión
if "diagnostico_actual" not in st.session_state:
    st.session_state.diagnostico_actual = None
if "archivo_id" not in st.session_state:
    st.session_state.archivo_id = None


@st.cache_resource
def obtener_modelo():
    """Carga el modelo en caché usando los pesos entrenados si existen."""
    pesos = MODEL_PATH if os.path.exists(MODEL_PATH) else None
    return DiagnosticoOncologicoModel(
        weights_path=pesos,
        classes=["Benigno", "Maligno"]
    )


def main():
    configurar_cabecera()
    
    # 1. CORREGIDO: Recogemos los 3 valores que devuelve ahora el panel lateral
    umbral, mostrar_cam, umbral_xai = renderizar_panel_lateral()

    tab_eval, tab_metricas, tab_metodologia = st.tabs([
        "🩺 Evaluación de Biopsia",
        "📊 Rendimiento y Métricas",
        "📚 Metodología Técnica"
    ])

    with tab_eval:
        archivo = st.file_uploader(
            "Cargue una muestra histopatológica (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"]
        )

        if archivo:
            # Si se sube una muestra diferente, resetear inferencia previa
            if st.session_state.archivo_id != archivo.file_id:
                st.session_state.diagnostico_actual = None
                st.session_state.archivo_id = archivo.file_id

            img = Image.open(archivo)
            col_visor, col_info = st.columns([1.2, 1])

            with col_visor:
                st.image(img, caption=f"Muestra cargada: {archivo.name}", use_container_width=True)

            with col_info:
                mostrar_ficha_tecnica(img, archivo.name)
                st.write("")
                if st.button("🚀 Analizar Muestra con ResNet-18", type="primary", use_container_width=True):
                    with st.spinner("Procesando muestra y extrayendo mapas Grad-CAM..."):
                        modelo = obtener_modelo()
                        # 2. CORREGIDO: Pasamos el umbral XAI del slider al método del modelo
                        st.session_state.diagnostico_actual = modelo.inferir_y_explicar(
                            img, 
                            umbral_activacion=umbral_xai
                        )

            # Persistencia visual de los resultados
            if st.session_state.diagnostico_actual:
                st.divider()
                mostrar_diagnostico(st.session_state.diagnostico_actual, umbral, mostrar_cam)
        else:
            st.session_state.diagnostico_actual = None
            st.session_state.archivo_id = None
            st.info("👋 Por favor, seleccione o arrastre una imagen histopatológica para comenzar.")

    with tab_metricas:
        mostrar_pestana_metricas()

    with tab_metodologia:
        mostrar_pestana_metodologia()


if __name__ == "__main__":
    main()