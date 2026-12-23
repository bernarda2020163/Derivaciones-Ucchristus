#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Desafío técnico – Talento UC CHRISTUS (Problema 6)
Derivaciones: clasificar y priorizar con IA.

Pipeline reproducible, local y sin envío de datos clínicos a servicios externos.
Cubre los 9 requisitos:
  1. Análisis exploratorio (EDA) de las 120 derivaciones y 40 etiquetas.
  2. Limpieza y anonimización PII (teléfonos, correos, RUT y nombres propios).
  3. Análisis de lenguaje natural (NLP).
  4. Comparación de modelos ML (Regresión Logística, SVM, Naive Bayes) vs regla simple.
  5. Validación cruzada estratificada y búsqueda de hiperparámetros (GridSearchCV).
  6. Evaluación de especialidad, urgencia y señales de alarma.
  7. Sistema de confianza y derivación automática a "Revisión humana".
  8. Pruebas de privacidad (CA2), casos límite (vacíos/ambiguos/negados) y respaldo (CA4).
  9. Generación de salida.csv (formato_salida.md), métricas y resumen técnico.

Ejecución:
    python pipeline_derivaciones_ucchristus.py
"""
# ---------------------------------------------------------------------------
## 1. Configuración inicial e importaciones
# ---------------------------------------------------------------------------
from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")



RANDOM_STATE = 42 # asegura que la división de datos y los resultados sean reproducibles cada vez que ejecutes el script.

ESPECIALIDADES_VALIDAS = [
    "Cardiología",
    "Traumatología",
    "Dermatología",
    "Gastroenterología",
    "Salud mental",
    "Otra",
]  # la lista cerrada de 6 especialidades

URGENCIAS_VALIDAS = ["Urgente", "Preferente", "Regular", "Revisión humana"] #los 4 estados permitidos


# ---------------------------------------------------------------------------
## 2. LECTURA DE ARCHIVOS Y ANÁLISIS EXPLORATORIO (EDA)
# ---------------------------------------------------------------------------

""" Al ejecutar main(), lo primero que hace el programa es leer derivaciones.csv (120 filas) 
    y etiquetas.csv (40 filas) y llamar a ejecutar_eda().
    Cuenta cuántos registros tienen etiqueta y cuántos no, 
    revisa nulos y calcula el mínimo, mediana, media y máximo de palabras por texto.
    Muestra cómo se distribuyen los rangos de edad, 
    las especialidades, las urgencias y las señales de alarma.
    Pasa el detector de privacidad por los 120 textos solo para reportar 
    cuántos documentos contienen correos, RUT, teléfonos o nombres.   
"""


def ejecutar_eda(df_der: pd.DataFrame, df_eti: pd.DataFrame) -> Dict:
    df_merged = df_der.merge(df_eti, on="derivacion_id", how="inner")
    long_palabras = df_der["texto"].fillna("").apply(lambda x: len(x.split()))

    conteo_pii_docs = 0
    totales_pii = {"email": 0, "rut": 0, "telefono": 0, "nombre": 0}
    for t in df_der["texto"].fillna(""):
        _, c = anonimizar_texto(t)
        if sum(c.values()) > 0:
            conteo_pii_docs += 1
        for k, v in c.items():
            totales_pii[k] += v

    resumen = {
        "n_derivaciones": len(df_der),
        "n_etiquetadas": len(df_eti),
        "n_no_etiquetadas": len(df_der) - len(df_eti),
        "nulos_derivaciones": df_der.isnull().sum().to_dict(),
        "edad_rango": df_der["edad_rango"].value_counts().to_dict(),
        "palabras_texto": {
            "min": int(long_palabras.min()),
            "mediana": float(long_palabras.median()),
            "media": round(float(long_palabras.mean()), 1),
            "max": int(long_palabras.max()),
        },
        "distribucion_especialidad": df_eti["especialidad"].value_counts().to_dict(),
        "distribucion_urgencia": df_eti["urgencia"].value_counts().to_dict(),
        "distribucion_alarma": df_eti["senal_de_alarma"].value_counts().to_dict(),
        "documentos_con_pii_detectado": conteo_pii_docs,
        "totales_pii_detectado": totales_pii,
    }
    return resumen


# ---------------------------------------------------------------------------
# 2. LIMPIEZA Y ANONIMIZACIÓN DE DATOS PERSONALES (PII) - R4 / CA2
# ---------------------------------------------------------------------------

"""_Antes de entrenar cualquier modelo o aplicar reglas, 
todo el texto se limpia con expresiones regulares (re):RE_EMAIL → reemplaza correos por [EMAIL_ANONIMIZADO]
.RE_RUT → reemplaza RUT chilenos por [RUT_ANONIMIZADO].
RE_TELEFONO → reemplaza teléfonos por [TELEFONO_ANONIMIZADO].
RE_NOMBRE_CONTEXTO → busca palabras como "paciente", "don", "sr.", "contacto", etc., y oculta el nombre que les sigue con [NOMBRE_ANONIMIZADO].
También existe verificar_sin_pii(), que sirve al final como auditoría automática para confirmar que no quedó ningún correo, RUT ni teléfono en la salida.   
"""

RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_RUT = re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b")
RE_TELEFONO = re.compile(
    r"(?:\+?56[\s.-]?)?(?:9[\s.-]?\d{4}[\s.-]?\d{4}|\d{2,3}[\s.-]?\d{3,4}[\s.-]?\d{4}|\d{8,9})"
)
RE_NOMBRE_CONTEXTO = re.compile(
    r"(?i)\b(?:paciente|don|doña|sr\.?|sra\.?|nombre|contacto|llamar a|atendido por)\s*[:\-]?\s*"
    r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,2})"
)


def anonimizar_texto(texto: str) -> Tuple[str, Dict[str, int]]:
    """Oculta correos, RUT, teléfonos y nombres en contexto antes de procesar."""
    if not isinstance(texto, str):
        return "", {"email": 0, "rut": 0, "telefono": 0, "nombre": 0}

    conteo = {"email": 0, "rut": 0, "telefono": 0, "nombre": 0}
    limpio = texto

    limpio, n = RE_EMAIL.subn("[EMAIL_ANONIMIZADO]", limpio)
    conteo["email"] = n

    limpio, n = RE_RUT.subn("[RUT_ANONIMIZADO]", limpio)
    conteo["rut"] = n

    limpio, n = RE_TELEFONO.subn("[TELEFONO_ANONIMIZADO]", limpio)
    conteo["telefono"] = n

    def _reemplazar_nombre(match: re.Match) -> str:
        prefix = match.group(0)[: match.start(1) - match.start(0)]
        return f"{prefix}[NOMBRE_ANONIMIZADO]"

    limpio, n = RE_NOMBRE_CONTEXTO.subn(_reemplazar_nombre, limpio)
    conteo["nombre"] = n

    return limpio, conteo


def verificar_sin_pii(texto: str) -> bool:
    """Devuelve True si el texto no contiene patrones PII detectables."""
    if not isinstance(texto, str):
        return True
    if RE_EMAIL.search(texto) or RE_RUT.search(texto) or RE_TELEFONO.search(texto):
        return False
    return True


# ---------------------------------------------------------------------------
# 4 Y 6. REGLAS DE SEGURIDAD, NEGACIÓN Y BASELINE DE PALABRAS CLAVE
# ---------------------------------------------------------------------------

"""Aquí viven las funciones determinísticas (no dependen de Machine Learning):

remover_frases_negadas(): borra cláusulas como "sin dolor de pecho", "niega sangrado" o "no presenta desmayo" para que una negación no se confunda con un síntoma real.

detectar_alarma_urgente() y detectar_preferente(): buscan patrones de riesgo vital o síntomas preferentes solo en la parte afirmativa del texto.

detectar_alarmas_negadas(): revisa específicamente si alguna señal de alarma apareció dentro de una negación, para poder mencionarla explícitamente en la explicación médica.

regla_simple_clasificar(): es el modelo base (baseline) que cuenta palabras clave sin usar ML. Sirve tanto para comparar resultados como para actuar de respaldo si el modelo 
principal falla.

extraer_dato_texto() y truncar_palabras(): toman un fragmento corto del texto anonimizado y garantizan que ninguna explicación supere las 30 palabras.
"""

PATRONES_NEGACION = re.compile(
    r"\b(?:sin|no presenta|niega|descarta|ausencia de|libre de|no refiere|ni)\b[^.,;]{0,45}"
)

SENALES_ALARMA_URGENTE = [
    r"dolor de pecho opresivo",
    r"dolor tor[aá]cico opresivo",
    r"opresi[oó]n precordial",
    r"desmayo.{0,25}palpitaci[oó]n",
    r"s[ií]ncope",
    r"sangrado digestivo",
    r"hematemesis|melena|heces negras",
    r"p[eé]rdida de fuerza.{0,30}esf[ií]nter",
    r"fractura expuesta",
    r"ideas? de suicidio.{0,25}plan|ideaci[oó]n suicida estructurada",
    r"erupci[oó]n extensa.{0,30}(?:fiebre|ampolla)",
    r"riesgo vital",
]

PALABRAS_PREFERENTE = [
    r"dolor persistente",
    r"no mejora con tratamiento",
    r"lunar que cambia|cambio.{0,15}lunar",
    r"baja de peso sin causa|p[eé]rdida de peso inexplicada",
    r"dificultad progresiva para tragar|disfagia progresiva",
    r"hipertensi[oó]n sin control|presi[oó]n.{0,15}descompensada",
]

KEYWORDS_ESPECIALIDAD = {
    "Cardiología": ["pecho", "corazón", "corazon", "palpitaciones", "hipertensión", "hipertension", "cardio", "presión", "presion", "taquicardia", "arritmia", "síncope", "sincope"],
    "Traumatología": ["fractura", "rodilla", "hombro", "esguince", "columna", "lumbar", "esfínter", "esfinter", "articulación", "articulacion", "hueso", "trauma", "tendón", "tendon"],
    "Dermatología": ["lunar", "erupción", "erupcion", "piel", "ampollas", "mucosas", "eczema", "psoriasis", "mancha", "prurito", "urticaria", "dermatitis"],
    "Gastroenterología": ["sangrado digestivo", "tragar", "disfagia", "estómago", "estomago", "gastritis", "hígado", "higado", "colon", "diarrea", "abdominal", "digestivo", "reflujo", "heces", "melena"],
    "Salud mental": ["suicidio", "suicida", "ansiedad", "depresión", "depresion", "pánico", "panico", "insomnio", "ánimo", "animo", "estrés", "estres", "psiquiátrico", "psiquiatrico", "angustia"],
}


def remover_frases_negadas(texto: str) -> str:
    """Elimina cláusulas negadas (ej. 'sin dolor de pecho') para evaluar alarmas reales."""
    return PATRONES_NEGACION.sub(" ", texto.lower())


def detectar_alarma_urgente(texto: str) -> List[str]:
    """Detecta señales de alarma activas (no negadas)."""
    texto_afirmativo = remover_frases_negadas(texto)
    hallazgos = []
    for patron in SENALES_ALARMA_URGENTE:
        m = re.search(patron, texto_afirmativo, flags=re.IGNORECASE)
        if m:
            hallazgos.append(m.group(0).strip())
    return hallazgos


def detectar_alarmas_negadas(texto: str) -> List[str]:
    """Identifica señales de alarma mencionadas dentro de una cláusula negada."""
    hallazgos = []
    for m_neg in PATRONES_NEGACION.finditer((texto or "").lower()):
        clausula = m_neg.group(0).strip()
        for patron in SENALES_ALARMA_URGENTE:
            if re.search(patron, clausula, flags=re.IGNORECASE):
                hallazgos.append(clausula)
                break
    return hallazgos


def detectar_preferente(texto: str) -> List[str]:
    texto_afirmativo = remover_frases_negadas(texto)
    hallazgos = []
    for patron in PALABRAS_PREFERENTE:
        m = re.search(patron, texto_afirmativo, flags=re.IGNORECASE)
        if m:
            hallazgos.append(m.group(0).strip())
    return hallazgos

def extraer_dato_texto(texto: str, max_len: int = 35) -> str:
    """Extrae un fragmento corto y anonimizado del texto para la explicación (CA3)."""
    if not texto or not texto.strip():
        return "sin contenido clínico"
    texto_sin_prefijo = re.sub(
        r"^Derivación desde atención primaria\.\s*(Derivación emitida por el equipo de atención primaria tras la evaluación en consulta\.\s*)?",
        "",
        texto.strip(),
        flags=re.IGNORECASE,
    )
    primera_oracion = re.split(r"[.;]", texto_sin_prefijo)[0].strip()
    if not primera_oracion:
        primera_oracion = texto.strip()
    palabras = primera_oracion.split()
    snippet = " ".join(palabras[:6])
    return snippet[:max_len].strip()


def truncar_palabras(texto: str, max_palabras: int = 30) -> str:
    """Garantiza cumplimiento estricto de CA3 (<= 30 palabras)."""
    palabras = texto.split()
    if len(palabras) <= max_palabras:
        return texto
    return " ".join(palabras[:max_palabras])



"""6. Comparación contra la regla simple
El script evalúa regla_simple_clasificar() sobre las mismas 40 derivaciones etiquetadas
e imprime su F1 macro en especialidad, su F1 macro en urgencia y sus falsos negativos críticos,
para poder compararla directamente contra los modelos ML"""


def regla_simple_clasificar(texto: str) -> Tuple[str, str, str]:
    """Baseline determinístico por palabras clave (sin NLP avanzado)."""
    t = (texto or "").lower()
    if not t.strip():
        return "Otra", "Revisión humana", "Texto vacío; requiere revisión humana."

    # Especialidad por mayor número de coincidencias
    scores = {
        esp: sum(1 for kw in kws if kw in t)
        for esp, kws in KEYWORDS_ESPECIALIDAD.items()
    }
    esp = max(scores, key=scores.get) if max(scores.values()) > 0 else "Otra"

    # Urgencia simple (nota: sensible a falsos positivos/negativos por negaciones)
    alarmas_simples = ["dolor de pecho", "desmayo", "sangrado", "fractura expuesta", "suicidio", "ampollas"]
    pref_simples = ["persistente", "lunar", "baja de peso", "tragar", "hipertensión", "hipertension"]

    for a in alarmas_simples:
        if a in t:
            return esp, "Urgente", f"Regla simple: detecta '{a}' en el texto."
    for p in pref_simples:
        if p in t:
            return esp, "Preferente", f"Regla simple: detecta '{p}' en el texto."

    return esp, "Regular", "Regla simple: sin palabras clave críticas."


# ------------------------------------------------------------------------------
# 5. ENTRENAMIENTO, VALIDACIÓN CRUZADA E HIPERPARÁMETROS Y COMPARACION DE MODELOS
# -------------------------------------------------------------------------------

    """En main() se cruzan (merge) las 120 derivaciones con las 40 etiquetas para quedarse 
    solo con los 40 registros etiquetados ya anonimizados (df_train).
    Luego llama a entrenar_y_comparar_modelos() dos veces: una para especialidad y otra para urgencia:
    Usa StratifiedKFold(n_splits=5) para que cada partición de validación mantenga la misma proporción de clases (clave con solo 40 ejemplos).
    Prueba 3 modelos combinados con TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True): 
    LogisticRegression, LinearSVC y MultinomialNB.
    Usa GridSearchCV optimizando f1_macro para encontrar el mejor hiperparámetro de cada uno.
    Guarda el modelo ganador, mide también el recall de Urgente y cuántos casos Urgente terminaron como Regular (falsos negativos críticos), y lo reentrena con los 40 textos.   
    """


def entrenar_y_comparar_modelos(X: pd.Series, y: pd.Series, tarea: str) -> Tuple[Pipeline, pd.DataFrame]:
    """Compara Regresión Logística, LinearSVC y Naive Bayes con StratifiedKFold."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidatos = {
        "LogisticRegression": (
            Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.5, 1.0, 2.0, 5.0]},
        ),
        "LinearSVC": (
            Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.25, 0.5, 1.0, 2.0]},
        ),
        "MultinomialNB": (
            Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("clf", MultinomialNB()),
            ]),
            {"clf__alpha": [0.1, 0.5, 1.0]},
        ),
    }

    resultados = []
    mejor_modelo = None
    mejor_f1 = -1.0

    for nombre, (pipe, grid) in candidatos.items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=1)
        gs.fit(X, y)
        y_pred = cross_val_predict(gs.best_estimator_, X, y, cv=cv)

        f1_mac = f1_score(y, y_pred, average="macro", zero_division=0)
        acc = accuracy_score(y, y_pred)
        rec_urg = None
        fn_critico = None
        if tarea == "urgencia":
            rec_urg = recall_score(y == "Urgente", y_pred == "Urgente", zero_division=0)
            fn_critico = int(((y == "Urgente") & (y_pred == "Regular")).sum())

        resultados.append({
            "tarea": tarea,
            "modelo": nombre,
            "mejores_params": str(gs.best_params_),
            "accuracy_cv": round(acc, 4),
            "f1_macro_cv": round(f1_mac, 4),
            "recall_urgente_cv": round(rec_urg, 4) if rec_urg is not None else None,
            "falsos_negativos_criticos": fn_critico,
        })

        if f1_mac > mejor_f1:
            mejor_f1 = f1_mac
            mejor_modelo = gs.best_estimator_

    # Reentrenar el mejor modelo con los 40 registros etiquetados
    mejor_modelo.fit(X, y)
    return mejor_modelo, pd.DataFrame(resultados)


# ---------------------------------------------------------------------------
# 7. MOTOR DE DECISIÓN HÍBRIDO (ML + REGLAS + CONFIANZA + REVISIÓN HUMANA)
# ---------------------------------------------------------------------------

"""Es el corazón del sistema. Recibe cada una de las 120 derivaciones, la anonimiza y aplica esta cascada de reglas:

Respaldo (CA4): si servicio_disponible=False, usa la regla simple y antepone [RESPALDO] en la explicación.

Caso vacío/corto: si tiene menos de 5 palabras, la manda directo a Revisión humana con confianza 0.0.

Predicción ML: calcula la especialidad predicha, la urgencia predicha y las probabilidades (predict_proba) de cada clase.

Decisión clínica final:

Si hay alarma activa → Urgente (confianza mínima 0.90).

Si el modelo ML predice Urgente → Urgente (confianza mínima 0.75).

Si hay incertidumbre (confianza < 0.45 o probabilidad de Urgente >= 0.28) → Revisión humana (si hubo una alarma negada, la cita en la explicación).

Si hay criterio preferente y el modelo dijo Regular → Preferente.

En otro caso → mantiene la predicción del modelo (Regular o Preferente).

Control de dominio: valida que la especialidad esté en la lista cerrada, que la urgencia sea válida y recorta la explicación a ≤ 30 palabras
"""

@dataclass
class MotorDerivaciones:
    modelo_esp: Pipeline
    modelo_urg: Pipeline
    umbral_confianza: float = 0.45
    servicio_disponible: bool = True

    def predecir_fila(self, derivacion_id: str, texto: str) -> Dict:
        texto_anon, _ = anonimizar_texto(texto)

        # Fallback obligatorio (CA4)
        if not self.servicio_disponible:
            esp, urg, exp = regla_simple_clasificar(texto_anon)
            exp = truncar_palabras(f"[RESPALDO] {exp} Dato: '{extraer_dato_texto(texto_anon)}'.")
            return {
                "derivacion_id": derivacion_id,
                "especialidad": esp,
                "urgencia": urg,
                "explicacion": exp,
                "confianza": 0.30,
            }

        # Caso borde: texto vacío o muy corto
        if not texto_anon or len(texto_anon.split()) < 5:
            return {
                "derivacion_id": derivacion_id,
                "especialidad": "Otra",
                "urgencia": "Revisión humana",
                "explicacion": truncar_palabras(
                    "Texto vacío o insuficiente para clasificar con seguridad; derivado a revisión humana."
                ),
                "confianza": 0.0,
            }

        # Predicción ML (usando probabilidades si el modelo lo soporta)
        esp_pred = str(self.modelo_esp.predict([texto_anon])[0])
        if hasattr(self.modelo_esp, "predict_proba"):
            esp_conf = float(np.max(self.modelo_esp.predict_proba([texto_anon])[0]))
        else:
            esp_conf = 0.60

        urg_pred = str(self.modelo_urg.predict([texto_anon])[0])
        if hasattr(self.modelo_urg, "predict_proba"):
            probs_urg = self.modelo_urg.predict_proba([texto_anon])[0]
            clases_urg = list(self.modelo_urg.classes_)
            urg_conf = float(np.max(probs_urg))
            prob_urgente = float(probs_urg[clases_urg.index("Urgente")]) if "Urgente" in clases_urg else 0.0
        else:
            urg_conf = 0.60
            prob_urgente = 0.50 if urg_pred == "Urgente" else 0.15

        # Reglas de seguridad clínica (sin falsos negativos críticos: R3 / CA1)
        alarmas = detectar_alarma_urgente(texto_anon)
        alarmas_negadas = detectar_alarmas_negadas(texto_anon)
        preferentes = detectar_preferente(texto_anon)
        dato = extraer_dato_texto(texto_anon)

        if alarmas:
            urg_final = "Urgente"
            confianza = round(max(urg_conf, 0.90), 2)
            explicacion = f"Señal de alarma activa ({alarmas[0]}); dato del texto: '{dato}'."
        elif urg_pred == "Urgente":
            urg_final = "Urgente"
            confianza = round(max(urg_conf, 0.75), 2)
            explicacion = f"Modelo detecta patrón urgente; dato del texto: '{dato}'."
        elif urg_conf < self.umbral_confianza or prob_urgente >= 0.28:
            # Incertidumbre -> Revisión humana (resultado seguro)
            urg_final = "Revisión humana"
            confianza = round(min(urg_conf, 0.49), 2)
            if alarmas_negadas:
                explicacion = f"Sin alarma activa ({alarmas_negadas[0]}); incertidumbre ({urg_conf:.2f}), pasa a revisión humana."
            else:
                explicacion = f"Incertidumbre en urgencia ({urg_conf:.2f}); pasa a revisión humana. Dato: '{dato}'."
        elif preferentes and urg_pred == "Regular":
            urg_final = "Preferente"
            confianza = round(max(urg_conf, 0.65), 2)
            explicacion = f"Criterio preferente ({preferentes[0]}); dato del texto: '{dato}'."
        else:
            urg_final = urg_pred
            confianza = round(min(max((esp_conf + urg_conf) / 2.0, 0.0), 1.0), 2)
            if alarmas_negadas and urg_final == "Regular":
                explicacion = f"Sin alarma activa ({alarmas_negadas[0]}); clasificado Regular para {esp_pred}."
            else:
                explicacion = f"Clasificado {urg_final} para {esp_pred}; dato: '{dato}'."

        # Validaciones de dominio (R1 / R2)
        if esp_pred not in ESPECIALIDADES_VALIDAS:
            esp_pred = "Otra"
        if urg_final not in URGENCIAS_VALIDAS:
            urg_final = "Revisión humana"

        return {
            "derivacion_id": derivacion_id,
            "especialidad": esp_pred,
            "urgencia": urg_final,
            "explicacion": truncar_palabras(explicacion, 30),
            "confianza": confianza,
        }


# ---------------------------------------------------------------------------
# 8. PRUEBAS DE PRIVACIDAD (CA2) Y CASOS LÍMITE
# ---------------------------------------------------------------------------

"""Se pone a prueba el motor con 4 casos sintéticos para verificar que no se rompa ni filtre datos:

TEST-VACIO: texto en blanco.

TEST-NEGACION: síntomas de alarma negados ("Sin dolor de pecho, sin desmayo, niega sangrado digestivo").

TEST-PII: texto con nombre, RUT, teléfono y correo inventados.

TEST-CA4-FALLBACK: simula una caída del servicio (servicio_disponible=False) para confirmar que aparece la marca RESPALDO
        
"""

def ejecutar_pruebas_unitarias(motor: MotorDerivaciones) -> Dict:
    casos_borde = [
        ("TEST-VACIO", ""),
        ("TEST-NEGACION", "Control habitual. Sin dolor de pecho, sin desmayo, niega sangrado digestivo."),
        ("TEST-PII", "Paciente Juan Pérez, RUT 12.345.678-9, tel +56912345678, correo test@falso.cl. Dolor de rodilla."),
    ]
    resultados_borde = {}
    for cid, ctexto in casos_borde:
        out = motor.predecir_fila(cid, ctexto)
        sin_pii = verificar_sin_pii(out["explicacion"])
        en_limite_palabras = len(out["explicacion"].split()) <= 30
        resultados_borde[cid] = {
            "urgencia": out["urgencia"],
            "sin_pii_en_salida": sin_pii,
            "cumple_30_palabras": en_limite_palabras,
            "explicacion": out["explicacion"],
        }

    # Prueba CA4 (respaldo cuando el servicio falla)
    motor_fallback = MotorDerivaciones(motor.modelo_esp, motor.modelo_urg, servicio_disponible=False)
    out_fb = motor_fallback.predecir_fila("TEST-FB", "Paciente con dolor de pecho opresivo.")
    resultados_borde["TEST-CA4-FALLBACK"] = {
        "marcado_respaldo": "RESPALDO" in out_fb["explicacion"],
        "urgencia": out_fb["urgencia"],
        "explicacion": out_fb["explicacion"],
    }
    return resultados_borde


# ---------------------------------------------------------------------------
# 9. ORQUESTACIÓN PRINCIPAL
# ---------------------------------------------------------------------------

"""Generación de salida.csv y validación de criterios
El script guarda las 120 predicciones en salida.csv con las 5 columnas exigidas (derivacion_id, especialidad, urgencia, explicacion, confianza) 
y comprueba automáticamente:
CA1: cuántas Urgente reales quedaron como Regular (debe ser 0) y cuántas pasaron a Revisión humana.
CA2: cuántas filas de salida.csv tienen PII detectable (debe ser 0).
CA3: cuántas explicaciones superan las 30 palabras (debe ser 0).   
"""

def main() -> None:
    df_der = pd.read_csv("derivaciones.csv")
    df_eti = pd.read_csv("etiquetas.csv")

    print("=== 1. ANÁLISIS EXPLORATORIO (EDA) ===")
    eda = ejecutar_eda(df_der, df_eti)
    print(json.dumps(eda, indent=2, ensure_ascii=False))

    # Anonimización previa a cualquier NLP / ML (R4)
    df_der["texto_anon"] = df_der["texto"].fillna("").apply(lambda t: anonimizar_texto(t)[0])
    df_train = df_der.merge(df_eti, on="derivacion_id", how="inner")

    print("\n=== 4 y 5. COMPARACIÓN DE MODELOS (CV ESTRATIFICADA 5-FOLD) ===")
    modelo_esp, res_esp = entrenar_y_comparar_modelos(df_train["texto_anon"], df_train["especialidad"], "especialidad")
    modelo_urg, res_urg = entrenar_y_comparar_modelos(df_train["texto_anon"], df_train["urgencia"], "urgencia")
    res_comparacion = pd.concat([res_esp, res_urg], ignore_index=True)
    print(res_comparacion.to_string(index=False))

    # Comparación contra regla simple en las 40 etiquetadas
    preds_simple = df_train["texto_anon"].apply(regla_simple_clasificar)
    esp_simple = preds_simple.apply(lambda x: x[0])
    urg_simple = preds_simple.apply(lambda x: x[1])
    fn_critico_simple = int(((df_train["urgencia"] == "Urgente") & (urg_simple == "Regular")).sum())

    print("\n--- Baseline Regla Simple (40 etiquetadas) ---")
    print(f"F1 macro especialidad: {f1_score(df_train['especialidad'], esp_simple, average='macro', zero_division=0):.4f}")
    print(f"F1 macro urgencia:     {f1_score(df_train['urgencia'], urg_simple, average='macro', zero_division=0):.4f}")
    print(f"Falsos negativos críticos (Urgente -> Regular): {fn_critico_simple}")

    # Motor híbrido final
    motor = MotorDerivaciones(modelo_esp=modelo_esp, modelo_urg=modelo_urg, umbral_confianza=0.45)

    # Generar salida.csv para las 120 derivaciones (formato_salida.md)
    filas_salida = [motor.predecir_fila(r.derivacion_id, r.texto) for r in df_der.itertuples()]
    df_salida = pd.DataFrame(filas_salida)
    df_salida.to_csv("salida.csv", index=False, encoding="utf-8")

    # Evaluación del motor híbrido sobre las 40 etiquetadas (CA1)
    df_eval = df_train.merge(df_salida, on="derivacion_id", suffixes=("_real", "_pred"))
    fn_criticos_hibrido = int(((df_eval["urgencia_real"] == "Urgente") & (df_eval["urgencia_pred"] == "Regular")).sum())
    pii_en_salida = sum(0 if verificar_sin_pii(e) else 1 for e in df_salida["explicacion"])
    excede_30 = sum(1 for e in df_salida["explicacion"] if len(str(e).split()) > 30)

    print("\n=== 6 y 7. VALIDACIÓN DE REGLAS Y CRITERIOS DE ACEPTACIÓN ===")
    print(f"CA1 - Urgentes clasificadas como Regular (debe ser 0): {fn_criticos_hibrido}")
    print(f"CA1 - Derivadas a Revisión humana (total 120):        {(df_salida['urgencia'] == 'Revisión humana').sum()}")
    print(f"CA2 - Filas con PII detectable en salida.csv:         {pii_en_salida}")
    print(f"CA3 - Explicaciones con > 30 palabras:                {excede_30}")

    print("\n=== 8. PRUEBAS UNITARIAS Y CASOS LÍMITE ===")
    pruebas = ejecutar_pruebas_unitarias(motor)
    print(json.dumps(pruebas, indent=2, ensure_ascii=False))

    print("\n=== 9. ARCHIVO GENERADO ===")
    print(f"salida.csv generado con {len(df_salida)} filas y columnas: {list(df_salida.columns)}")


if __name__ == "__main__":
    main()
