import os
import streamlit as st
import pandas as pd
from PIL import Image

REPORTS_DIR = os.path.join("reports", "figures")


def configurar_cabecera():
    col_icon, col_txt = st.columns([1, 8])
    with col_icon:
        st.title("🔬")
    with col_txt:
        st.title("Plataforma Asistida de Diagnóstico Histopatológico")
        st.caption("Visión por Computador, Deep Learning y Explicabilidad (XAI) | Trabajo de Fin de Grado")
    st.divider()


def renderizar_panel_lateral():
    with st.sidebar:
        st.header("⚙️ Parámetros de Control")
        umbral_alerta = st.slider("Umbral de Decisión Diagnóstica", 0.50, 0.95, 0.70, 0.05)
        
        # NUEVO: Slider para regular el umbral clínico del Grad-CAM que se pasa al modelo
        st.markdown("---")
        st.markdown("### 🎛️ Parámetros XAI")
        umbral_xai = st.slider(
            "Umbral de Activación Grad-CAM", 
            min_value=0.1, max_value=0.9, value=0.4, step=0.05,
            help="Define la sensibilidad del mapa térmico para calcular el porcentaje de tejido sospechoso."
        )

        mostrar_cam = st.toggle("Activar Mapa Térmico Grad-CAM", value=True)

        st.divider()
        st.markdown("### ℹ️ Estado del Sistema")
        modelo_path = os.path.join("models", "best_model.pth")
        if os.path.exists(modelo_path):
            st.success("🟢 Pesos del TFG cargados (`best_model.pth`)")
        else:
            st.warning("🟠 Modo base activo (Sin checkpoint local)")

        st.divider()
        st.markdown("### ⚠️ Advertencia Ética")
        st.caption(
            "Herramienta experimental de soporte a la decisión diagnóstica. "
            "No sustituye la confirmación por un patólogo colegiado."
        )
    return umbral_alerta, mostrar_cam, umbral_xai


def mostrar_ficha_tecnica(imagen_pil, nombre_archivo):
    st.markdown("##### 📋 Datos de la Muestra")
    st.markdown(f"""
    * **Archivo:** `{nombre_archivo}`
    * **Resolución original:** `{imagen_pil.size[0]} x {imagen_pil.size[1]} px`
    * **Formato / Modo:** `{imagen_pil.format or 'Desconocido'} / {imagen_pil.mode}`
    """)


def mostrar_diagnostico(res, umbral, mostrar_cam):
    clase = res["clase"]
    conf = res["confianza"]
    porcentaje_afectacion = res.get("porcentaje_afectacion", 0.0)
    es_maligno = "malign" in clase.lower()

    if es_maligno and conf >= umbral:
        st.error(f"🚨 **Hallazgo Diagnóstico: {clase.upper()}** (Confianza: {conf * 100:.1f}%)")
    elif not es_maligno and conf >= umbral:
        st.success(f"✅ **Hallazgo Diagnóstico: {clase.upper()}** (Confianza: {conf * 100:.1f}%)")
    else:
        st.warning(f"⚠️ **Resultado Inconcluso:** Confianza ({conf * 100:.1f}%) inferior al umbral seleccionado ({umbral * 100:.1f}%).")

    # MODIFICADO: Dividimos en 3 columnas en lugar de 2 para incluir el porcentaje de afectación tisular
    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric("Patología Estimada", clase)
    with col_m2:
        st.metric("Grado de Certeza", f"{conf * 100:.1f}%")
    with col_m3:
        st.metric(
            "Área Sospechosa", 
            f"{porcentaje_afectacion:.2f}%",
            help="Porcentaje de superficie tisular (excluyendo fondo blanco) que supera el umbral de activación."
        )

    st.progress(conf)

    st.markdown("##### Probabilidad por Clase")
    df = pd.DataFrame(list(res["desglose"].items()), columns=["Clase", "Probabilidad (%)"]).set_index("Clase")
    st.bar_chart(df)

    if mostrar_cam and "cam_pil" in res:
        st.markdown("##### Explicabilidad Visual mediante Grad-CAM")
        st.image(res["cam_pil"], caption="Regiones tisulares con mayor influencia en la activación de la red", use_container_width=True)


def mostrar_pestana_metricas():
    st.subheader("Evaluación Experimental y Validación del Modelo")
    st.write("Métricas y curvas obtenidas sobre el conjunto de validación independiente.")

    # Buscar en reports/figures o como respaldo en models/
    ruta_oficial = os.path.join("reports", "figures", "training_history.png")
    ruta_legacy = os.path.join("models", "training_history.png")
    
    grafica_entrenamiento = ruta_oficial if os.path.exists(ruta_oficial) else (ruta_legacy if os.path.exists(ruta_legacy) else None)
    matriz_confusion = os.path.join("reports", "figures", "confusion_matrix.png")
    curva_roc = os.path.join("reports", "figures", "roc_curve.png")

    if grafica_entrenamiento and os.path.exists(grafica_entrenamiento):
        st.markdown("#### Curvas de Aprendizaje (Loss y Accuracy)")
        st.image(Image.open(grafica_entrenamiento), use_container_width=True)
    else:
        st.info("Aún no se ha generado 'training_history.png'. Ejecuta el script de entrenamiento.")

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(matriz_confusion):
            st.markdown("#### Matriz de Confusión")
            st.image(Image.open(matriz_confusion), use_container_width=True)
        else:
            st.info("No se encontró 'confusion_matrix.png'. Ejecuta evaluate.py.")

    with col2:
        if os.path.exists(curva_roc):
            st.markdown("#### Curva ROC - AUC")
            st.image(Image.open(curva_roc), use_container_width=True)
        else:
            st.info("No se encontró 'roc_curve.png'. Ejecuta evaluate.py.")

def mostrar_pestana_metodologia():
    st.subheader("Arquitectura del Sistema y Pipeline")
    st.markdown("""
    * **Arquitectura de Red:** ResNet-18 con Transfer Learning sobre pesos residuales.
    * **Afinamiento (Fine-Tuning):** Descongelación del último bloque convolucional (`layer4`) y reentrenamiento de la cabeza densa (`Linear`).
    * **Explicabilidad (XAI):** Grad-CAM calcula los gradientes de la clase predicha con respecto a los mapas de activación de `layer4`, proyectando el mapa térmico resultante sobre la imagen original.
    * **Normalización:** Espacio RGB con media $\mu = [0.485, 0.456, 0.406]$ y desviación $\sigma = [0.229, 0.224, 0.225]$.
    """)