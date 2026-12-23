"""
pip install -r requirements.txt
streamlit run app.py
    """


import pandas as pd
import streamlit as st
from pipeline_derivaciones_ucchristus import (
    MotorDerivaciones,
    anonimizar_texto,
    detectar_alarma_urgente,
    detectar_alarmas_negadas,
    entrenar_y_comparar_modelos,
    verificar_sin_pii,
)

st.set_page_config(
    page_title="Demo Derivaciones – UC CHRISTUS",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Clasificación y Priorización de Derivaciones Clínicas")
st.caption(
    "Desafío Técnico Talento UC CHRISTUS (Problema 6) · Ejecución 100 % local · Datos ficticios"
)


@st.cache_data
def cargar_salida():
    return pd.read_csv("salida.csv")


@st.cache_resource
def cargar_motor():
    """Entrena una sola vez los mismos modelos de pipeline_derivaciones_ucchristus.py."""
    df_der = pd.read_csv("derivaciones.csv")
    df_eti = pd.read_csv("etiquetas.csv")
    df_der["texto_anon"] = df_der["texto"].fillna("").apply(lambda t: anonimizar_texto(t)[0])
    df_train = df_der.merge(df_eti, on="derivacion_id", how="inner")

    modelo_esp, _ = entrenar_y_comparar_modelos(
        df_train["texto_anon"], df_train["especialidad"], "especialidad"
    )
    modelo_urg, _ = entrenar_y_comparar_modelos(
        df_train["texto_anon"], df_train["urgencia"], "urgencia"
    )
    return MotorDerivaciones(modelo_esp=modelo_esp, modelo_urg=modelo_urg, umbral_confianza=0.45)


df = cargar_salida()
motor = cargar_motor()

tab1, tab2 = st.tabs(["📊 Explorar salida.csv (120 casos)", "🧪 Probar texto en vivo"])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total derivaciones", len(df))
    col2.metric("En Revisión humana", int((df["urgencia"] == "Revisión humana").sum()))
    col3.metric("Urgentes detectadas", int((df["urgencia"] == "Urgente").sum()))
    pii_ok = all(verificar_sin_pii(str(x)) for x in df["explicacion"])
    col4.metric("Fugas de PII (CA2)", "0" if pii_ok else "Revisar")

    st.divider()

    f1, f2, f3 = st.columns([1, 1, 2])
    urg_sel = f1.multiselect(
        "Filtrar por urgencia",
        options=sorted(df["urgencia"].unique()),
        default=sorted(df["urgencia"].unique()),
    )
    esp_sel = f2.multiselect(
        "Filtrar por especialidad",
        options=sorted(df["especialidad"].unique()),
        default=sorted(df["especialidad"].unique()),
    )
    busqueda = f3.text_input("Buscar en ID o explicación", placeholder="Ej: DER-006 o negación")

    df_filtrado = df[df["urgencia"].isin(urg_sel) & df["especialidad"].isin(esp_sel)]
    if busqueda.strip():
        mask = (
            df_filtrado["derivacion_id"].str.contains(busqueda, case=False, na=False)
            | df_filtrado["explicacion"].str.contains(busqueda, case=False, na=False)
        )
        df_filtrado = df_filtrado[mask]

    st.dataframe(df_filtrado, use_container_width=True, hide_index=True)

with tab2:
    st.markdown(
        "Ingresa una derivación ficticia para ver en tiempo real el resultado completo del "
        "**motor híbrido** (anonimización PII + reglas de seguridad + negaciones + ML)."
    )
    texto_usuario = st.text_area(
        "Texto de derivación (ficticio):",
        height=140,
        value="Paciente Juan Pérez, RUT 12.345.678-9, tel +56912345678. "
              "Sin dolor de pecho ni desmayo; niega sangrado digestivo. Control habitual.",
    )
    modo_respaldo = st.checkbox("Simular caída del modelo principal (Modo respaldo CA4)")

    if st.button("Analizar derivación", type="primary"):
        texto_anon, conteo_pii = anonimizar_texto(texto_usuario)

        st.subheader("1. Texto anonimizado (R4 / CA2)")
        st.info(texto_anon if texto_anon.strip() else "Texto vacío")
        st.caption(f"Patrones ocultados: {conteo_pii}")

        # Ejecutar el motor real (mismo flujo que salida.csv)
        motor_eval = MotorDerivaciones(
            modelo_esp=motor.modelo_esp,
            modelo_urg=motor.modelo_urg,
            umbral_confianza=motor.umbral_confianza,
            servicio_disponible=not modo_respaldo,
        )
        resultado = motor_eval.predecir_fila("DEMO-LIVE", texto_usuario)

        st.subheader("2. Resultado del motor híbrido")
        c1, c2, c3 = st.columns(3)
        c1.metric("Especialidad", resultado["especialidad"])
        c2.metric("Urgencia", resultado["urgencia"])
        c3.metric("Confianza", f"{resultado['confianza']:.2f}")

        if resultado["urgencia"] == "Urgente":
            st.error(f"**Explicación:** {resultado['explicacion']}")
        elif resultado["urgencia"] == "Preferente":
            st.warning(f"**Explicación:** {resultado['explicacion']}")
        elif resultado["urgencia"] == "Revisión humana":
            st.info(f"**Explicación:** {resultado['explicacion']}")
        else:
            st.success(f"**Explicación:** {resultado['explicacion']}")

        # Detalle extra de reglas para transparencia clínica
        alarmas = detectar_alarma_urgente(texto_anon)
        negadas = detectar_alarmas_negadas(texto_anon)
        if alarmas or negadas:
            with st.expander("Ver detalle de señales de alarma y negaciones"):
                if alarmas:
                    st.write("**Alarmas activas:**", alarmas)
                if negadas:
                    st.write("**Alarmas descartadas por negación:**", negadas)
