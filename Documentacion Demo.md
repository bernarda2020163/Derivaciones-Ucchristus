# 🏥 Demo Interactiva — Clasificación y Priorización de Derivaciones
### Desafío Técnico · Talento UC CHRISTUS (Problema 6)

# Guía de la Demo Interactiva (Streamlit)
**Desafío Técnico – Talento UC CHRISTUS (Problema 6)**

Esta aplicación web liviana permite explorar los resultados de las **120 derivaciones** (`salida.csv`) y probar **en tiempo real** el motor híbrido de anonimización, negaciones, reglas de seguridad clínica y Machine Learning, manteniendo la ejecución **100 % local** y sin enviar datos clínicos a servicios externos.


## 🧭 1. ¿Cómo funciona la demo?

La aplicación (`app.py`) se conecta directamente al pipeline principal (`pipeline_derivaciones_ucchristus.py`) y se organiza en **dos pestañas**:

### Pestaña 1: Explorar `salida.csv` (120 casos)

* **KPIs de cumplimiento:** Muestra el total de derivaciones, cuántas fueron enviadas a `Revisión humana`, cuántas fueron clasificadas como `Urgente` y la auditoría de privacidad **CA2** (`0` fugas de PII).
* **Filtros interactivos:** Permite filtrar dinámicamente por `urgencia` (`Urgente`, `Preferente`, `Regular`, `Revisión humana`) y por `especialidad`.
* **Buscador:** Permite buscar por identificador (ej. `DER-006`) o por palabras clave dentro de la columna `explicacion` (ej. `negación` o `alarma`).

### Pestaña 2: Probar texto en vivo
Permite ingresar cualquier derivación ficticia y ejecutar el mismo flujo de `MotorDerivaciones.predecir_fila()` que generó `salida.csv`:
1. **Anonimización PII previa (R4 / CA2):** Enmascara correos, RUT, teléfonos y nombres en contexto, mostrando el texto limpio y el conteo de patrones ocultados.
2. **Entrenamiento cacheado (`@st.cache_resource`):** Entrena una sola vez los clasificadores TF-IDF con las 40 derivaciones etiquetadas (`derivaciones.csv` + `etiquetas.csv`) para responder al instante en cada clic.
3. **Motor híbrido (ML + Reglas + Confianza):**
   * Prioriza **señales de alarma activas** (`Urgente`), excluyendo cláusulas negadas.
   * Ante baja confianza (`< 0.45`) o riesgo no despreciable de urgencia (`>= 0.28`), deriva a **`Revisión humana`**.
   * Cita explícitamente en la explicación cuando una alarma fue descartada por negación (ej. *"Sin alarma activa (niega sangrado digestivo)"*).
4. **Simulación de respaldo (CA4):** Incluye una casilla para simular la caída del modelo principal y comprobar que el sistema responde con la regla simple etiquetada como `[RESPALDO]`.

---

## 🚀 2. Cómo ejecutarla

### En local
Asegúrate de tener en la misma carpeta: `app.py`, `pipeline_derivaciones_ucchristus.py`, `derivaciones.csv`, `etiquetas.csv`, `salida.csv` y `requirements.txt`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abrirá automáticamente en `http://localhost:8501`.

<img width="1827" height="1069" alt="Demo en local" src="https://github.com/user-attachments/assets/55c370f0-3a6d-4220-aac9-7d3052d2cb34" />

<img width="1556" height="1069" alt="Ejemplo demo 1a" src="https://github.com/user-attachments/assets/d07e8277-a326-4bd5-913b-90953789f1aa" />

<img width="1295" height="1046" alt="Ejemplo demo 1b" src="https://github.com/user-attachments/assets/a00b78bf-9ee1-41e8-8445-11f14e0494a8" />



### En la nube (Streamlit Community Cloud) share.streamlit.io

https://derivaciones-ucchristus-jnddda35vnyhzlmhxnf7qu.streamlit.app/

---
## 🧪  3. Diez casos de prueba (complejidad y especialidades)

Copia y pega cualquiera de estos textos ficticios en la pestaña **«Probar texto en vivo»** para verificar el comportamiento del sistema:

### 1. Cardiología — Urgente con PII y negación cruzada (Alta complejidad)
> `Paciente Carlos Rojas, RUT 11.222.333-4, tel +56911223344, correo carlos.rojas@falso.cl. Acude por dolor de pecho opresivo irradiado al brazo izquierdo desde hace 40 minutos. Niega sangrado digestivo y sin fiebre.`
* **Qué prueba:** Enmascaramiento de 4 tipos de PII + detección de alarma real (`dolor de pecho opresivo`) ignorando la negación de otro síntoma.
* **Resultado esperado:** **Urgente** (Cardiología).

### 2. Cardiología — Negación de alarma / Control estable (Media complejidad)
> `Control anual en atención primaria por hipertensión en tratamiento. Sin dolor de pecho, sin desmayo ni palpitaciones. Adherente a sus medicamentos habituales.`
* **Qué prueba:** El filtro de negaciones evita una falsa alarma urgente.
* **Resultado esperado:** **Regular** o **Revisión humana** (indicando explícitamente la alarma descartada por negación).

### 3. Gastroenterología — Urgente (Alta complejidad)
> `Derivación urgente desde SAPU. Paciente presenta sangrado digestivo con deposiciones negras y mareos al ponerse de pie. Se solicita evaluación inmediata.`
* **Qué prueba:** Detección de señal de alarma vital (`sangrado digestivo`).
* **Resultado esperado:** **Urgente** (Gastroenterología).

### 4. Gastroenterología — Preferente (Baja-media complejidad)
> `Consulta por dificultad progresiva para tragar alimentos sólidos en las últimas tres semanas, asociada a baja de peso sin causa aparente. Sin dolor abdominal agudo.`
* **Qué prueba:** Detección de criterios **preferentes** (`dificultad progresiva para tragar`, `baja de peso sin causa`) sin alarma vital inmediata.
* **Resultado esperado:** **Preferente** (Gastroenterología).

### 5. Traumatología — Urgente con PII parcial (Alta complejidad)
> `Contacto: ana.lopez@falso.cl. Derivación tras caída en bicicleta en vía pública; presenta fractura expuesta en pierna derecha. Se deriva para estabilización y manejo especializado.`
* **Qué prueba:** Ocultamiento de correo + alarma crítica (`fractura expuesta`).
* **Resultado esperado:** **Urgente** (Traumatología).

### 6. Traumatología — Regular (Baja complejidad)
> `Evaluación de dolor leve en rodilla izquierda tras caminata larga. Sin bloqueo articular, sin pérdida de fuerza ni compromiso de esfínteres. Se sugiere control ambulatorio.`
* **Qué prueba:** Molestia leve con negación de una alarma grave de columna/trauma (`esfínteres`).
* **Resultado esperado:** **Regular** o **Revisión humana** (sin alarma activa).

### 7. Dermatología — Preferente (Media complejidad)
> `Paciente doña Lucía Méndez, tel +56999887766. Consulta por lunar que cambia de color y bordes en la espalda en los últimos dos meses. Sin fiebre ni ampollas en mucosas.`
* **Qué prueba:** Anonimización de nombre y teléfono + criterio preferente (`lunar que cambia`) + negación de alarma dermatológica (`ampollas`).
* **Resultado esperado:** **Preferente** (Dermatología).

### 8. Salud mental — Urgente (Alta complejidad)
> `Evaluación prioritaria por cuadro depresivo severo. Paciente refiere ideas de suicidio con plan estructurado en la última semana. Se deriva con acompañante familiar.`
* **Qué prueba:** Detección de riesgo vital psiquiátrico (`ideas de suicidio... plan`).
* **Resultado esperado:** **Urgente** (Salud mental).

### 9. Otra — Regular / Administrativo (Baja complejidad)
> `Solicitud de certificado médico para actividad deportiva y control de rutina. Sin síntomas de alarma, sin dolor de pecho ni dificultades para respirar.`
* **Qué prueba:** Caso de tamizaje/certificado sin síntomas ni especialidad específica.
* **Resultado esperado:** **Regular** o **Revisión humana** (`Otra`).

### 10. Caso límite — Texto vacío o insuficiente (Prueba de robustez)
> `Pendiente.`
* **Qué prueba:** Manejo seguro de textos demasiado cortos (< 5 palabras) o vacíos.
* **Resultado esperado:** **Revisión humana** (`Otra`), confianza `0.0`, sin caer en errores ni clasificar como `Regular`.


## 🎨 4. Prueba del modo respaldo (CA4)
Para validar el criterio de aceptación **CA4**, pega el **caso #1** o el **caso #3** en la pestaña *Probar texto en vivo*, marca la casilla **«Simular caída del modelo principal (Modo respaldo CA4)»** y haz clic en **Analizar derivación**. La explicación deberá comenzar con `[RESPALDO]` y utilizar la regla simple de palabras clave.
