# Derivaciones-Ucchristus
# Challenge Problema 6 Derivaciones Clínicas

## Decisiones técnicas y uso de IA

## 🏗️ 1. Arquitectura elegida y modelo de priorización

Dado que solo existen **40 derivaciones etiquetadas** (`18 Regular`, `14 Preferente`, `8 Urgente`) y **80 sin etiquetar**, se descartó generar datos sintéticos de entrenamiento y se implementó una **arquitectura híbrida 100 % local** (`pipeline_derivaciones_ucchristus.py`), sin envío de información clínica a servicios externos:

- 🔒 **Anonimización PII previa (R4 / CA2):** Antes de cualquier procesamiento NLP/ML se enmascaran correos, RUT, teléfonos y nombres en contexto (**3 correos, 2 RUT, 5 teléfonos y 53 nombres** detectados). Se logró **0 fugas de PII** en `salida.csv`.
- 🩺 **Reglas de seguridad clínica y negaciones:** Detección determinística de señales de alarma activas excluyendo cláusulas negadas (ej. *"sin dolor de pecho"*, *"niega sangrado digestivo"*) y criterios preferentes. Además, se incluyó `detectar_alarmas_negadas()` para citar explícitamente en la explicación cuando una alarma fue descartada por negación.
- 🤖 **Machine Learning + comparación con regla simple:** Con validación cruzada estratificada (5-fold) y `GridSearchCV` sobre TF-IDF, **Regresión Logística** obtuvo el mejor desempeño en urgencia frente a los demás modelos y la regla simple. En especialidad, la **regla simple** superó ampliamente al ML debido al tamaño reducido de la muestra.

### 📊 Comparativa de desempeño (Validación Cruzada 5-fold)

| Tarea | Modelo / Enfoque | F1 Macro | Recall Urgente | Resultado |
| :--- | :--- | :---: | :---: | :--- |
| **Urgencia** | **Regresión Logística (TF-IDF)** | **0,5030** | **0,375** | 🥇 Mejor modelo ML |
| **Urgencia** | Regla simple (palabras clave) | 0,4701 | — | Baseline |
| **Urgencia** | `LinearSVC` | 0,3865 | — | — |
| **Urgencia** | `MultinomialNB` | 0,3231 | — | — |
| **Especialidad** | **Regla simple (palabras clave)** | **0,7588** | — | 🥇 Supera ampliamente al ML |
| **Especialidad** | `MultinomialNB` | 0,2257 | — | Muestra insuficiente |

- 🛡️ **Motor de decisión y priorización segura (R3 / CA1):** Combina reglas y probabilidades. Si existe señal de alarma activa → `Urgente`; si hay incertidumbre (`confianza < 0,45` o `probabilidad de Urgente >= 0,28`) → **`Revisión humana`**.
  - **Resultado final:** **0 falsos negativos críticos** (`Urgente → Regular`) y **87 de 120 derivaciones (72,5 %)** enviadas a revisión humana.
- 🛟 **Respaldo (CA4) y costo:** Si el modelo principal no está disponible, responde con la regla simple etiquetada con `[RESPALDO]`. **Costo estimado por derivación: `$0 USD`** (ejecución local con `pandas`, `numpy` y `scikit-learn`).

## 🧪 2. Cómo validé los casos límite

Se implementó la función `ejecutar_pruebas_unitarias()` dentro del mismo script para validar automáticamente los escenarios críticos:

| Prueba | Entrada / Escenario | Resultado esperado y observado | Estado |
| :--- | :--- | :--- | :---: |
| **`TEST-VACIO`** | Texto vacío o de menos de 5 palabras | Clasificado como `Revisión humana` con confianza `0.0` y explicación **≤ 30 palabras**. | ✅ Pasó |
| **`TEST-NEGACION`** | *"Control habitual. Sin dolor de pecho, sin desmayo, niega sangrado digestivo."* | No se dispara falsa alarma urgente; la explicación reporta explícitamente: *"Sin alarma activa (niega sangrado digestivo); incertidumbre (0.37), pasa a revisión humana."* | ✅ Pasó |
| **`TEST-PII`** | Texto con nombre, RUT, teléfono y correo sintéticos | Se verifica que ningún dato personal aparezca en la salida ni en la explicación (`sin_pii_en_salida: true`). | ✅ Pasó |
| **`TEST-CA4-FALLBACK`** | Simulación de indisponibilidad del modelo (`servicio_disponible=False`) | Devuelve la regla simple marcada con `[RESPALDO]`. | ⚠️ Hallazgo |

> **⚠️ Hallazgo detectado en `TEST-CA4-FALLBACK`:** La regex `RE_NOMBRE_CONTEXTO` enmascaró la palabra clínica posterior a *"Paciente"* en esa frase sintética, haciendo que el respaldo marcara `Regular`. Se documentó como mejora prioritaria (**restringir la regex con un diccionario de stop-words clínicas**).


## 🤝 3. Qué herramientas de IA usé y qué corregí manualmente

- **🤖 Uso de IA (Gemini):**
  - Apoyo en la estructuración inicial del pipeline reproducible en Python.
  - Redacción de expresiones regulares para detección de PII y negaciones.
  - Borrador de la documentación técnica.
- **✍️ Revisión y correcciones manuales:**
  - Verificación del cumplimiento estricto de las **7 reglas de negocio** y los **5 criterios de aceptación** (esquema exacto de `salida.csv`, límite de ≤ 30 palabras por explicación y 0 fugas de PII).
  - Incorporación de `detectar_alarmas_negadas()` para aumentar la transparencia clínica de las explicaciones frente al médico revisor.
  - Ejecución y análisis de las pruebas unitarias y métricas de validación cruzada, identificando y documentando los **3 puntos de mejora**:
    1. El bajo F1 de ML en especialidad.
    2. El sobre-enmascaramiento de `RE_NOMBRE_CONTEXTO` en el fallback.
    3. La estrategia de *active learning* para reducir la tasa de `Revisión humana` sin sacrificar seguridad.

