import streamlit as st
import pandas as pd

def configurar_cabecera():
    """Muestra el título principal y la descripción del proyecto."""
    col_icon, col_txt = st.columns([1, 7])
    with col_icon:
        st.title("🧠")
    with col_txt:
        st.title("Plataforma de Visión por Computador")
        st.caption("Proyecto de Fin de Grado | Grado en Ingeniería Informática - UNIR")
    st.divider()

def renderizar_panel_lateral():
    """Gestiona la barra lateral con la configuración y parámetros del sistema."""
    with st.sidebar:
        st.header("⚙️ Parámetros")
        umbral = st.slider("Umbral de confianza mínimo", 0.0, 1.0, 0.50, step=0.05)
        mostrar_top3 = st.checkbox("Mostrar desglose de probabilidades", value=True)
        
        st.divider()
        st.markdown("### ℹ️ Estado del Sistema")
        st.success("🟢 Backend listo")
        st.caption("Entorno de ejecución: PyTorch / Local")
        
    return umbral, mostrar_top3

def mostrar_ficha_tecnica_imagen(imagen_pil, nombre_archivo):
    """Muestra los metadatos más importantes de la imagen subida."""
    st.markdown("### 📄 Detalles de la Muestra")
    st.markdown(f"""
    * **Archivo:** `{nombre_archivo}`
    * **Formato original:** `{imagen_pil.format}`
    * **Dimensiones:** `{imagen_pil.size[0]} x {imagen_pil.size[1]} px`
    * **Modo de color:** `{imagen_pil.mode}`
    """)

def mostrar_resultados_clasificacion(resultado, umbral_minimo, permitir_top3):
    """Pinta las tarjetas de métricas, gráficos de probabilidad y observaciones."""
    confianza = resultado["confianza"]
    clase = resultado["clase_principal"]
    
    if confianza >= umbral_minimo:
        st.success("✅ **Inferencia realizada correctamente.**")
        
        # Métricas en columnas
        col_res1, col_res2 = st.columns(2)
        col_res1.metric(label="Clase Predicha", value=clase)
        col_res2.metric(label="Confianza", value=f"{confianza * 100:.1f}%")
        
        st.progress(confianza)
        
        # Gráfico interactivo si está activo
        if permitir_top3 and "top_predicciones" in resultado:
            st.markdown("#### 📊 Distribución de Probabilidades")
            df_prob = pd.DataFrame(
                list(resultado["top_predicciones"].items()),
                columns=["Clase", "Probabilidad (%)"]
            ).set_index("Clase")
            
            st.bar_chart(df_prob)

        st.info(f"💡 **Observaciones del modelo:** {resultado['detalles']}")
    else:
        st.warning(f"⚠️ La confianza ({confianza * 100:.1f}%) es inferior al umbral mínimo requerido ({umbral_minimo * 100:.1f}%).")