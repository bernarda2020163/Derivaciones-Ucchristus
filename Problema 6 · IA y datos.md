# 🏥 Problema 6 · IA y datos
## 🎯 Derivaciones: clasificar y priorizar con IA

Construir un componente que lea derivaciones escritas por médicos de atención primaria, proponga la especialidad de destino y la urgencia, explique por qué, y nunca deje pasar como normal algo que podría ser urgente.

---

## 🚨 El problema
Una red de salud ficticia recibe cientos de derivaciones al día en texto libre, y una persona las lee una por una para decidir a qué especialista van y con qué urgencia. Algunas urgentes esperan en la misma fila que las de control. Además, los textos traen teléfonos, correos o RUT de las personas que no deberían circular.

## 👥 Quién lo usa

| Rol | Responsabilidad |
| :--- | :--- |
| 👩‍💼 **Gestora de derivaciones** | Revisa la propuesta y decide. |
| 👨‍⚕️ **Médico revisor** | Atiende los casos que el sistema marca para revisión humana. |
| 🛡️ **Responsable de privacidad** | Exige que no circulen datos personales. |

## Historias de usuario
- 👩‍💼 Como **gestora**, quiero una propuesta de especialidad y de urgencia por cada derivación, con una explicación breve.
- ⚠️ Como **gestora**, quiero que las derivaciones dudosas o con señales de alarma pasen a **revisión humana**.
- 👨‍⚕️ Como **médico revisor**, quiero ver por qué el sistema pidió mi revisión.
- 🔒 Como **responsable de privacidad**, quiero que ningún dato personal salga en las respuestas ni se envíe a un servicio externo.
- 📊 Como **jefatura**, quiero saber con números cuánto acierta el componente y compararlo con una regla simple.

## Reglas de negocio

| Código | Descripción |
| :--- | :--- |
| **R1** | **Salida por derivación:** especialidad (lista cerrada), urgencia (`Urgente`, `Preferente` o `Regular`), explicación de **≤ 30 palabras** y una marca de confianza. |
| **R2** | **Especialidades permitidas:** `Cardiología`, `Traumatología`, `Dermatología`, `Gastroenterología`, `Salud mental` y `Otra`. |
| **R3** | 🔴 **Seguridad primero:** el error más grave es clasificar como `Regular` una derivación `Urgente`. Ante la duda, pasa a **«revisión humana»** (resultado seguro). |
| **R4** | 🔒 **Privacidad:** los teléfonos, correos y RUT inventados se ocultan **antes** de procesarlos y no pueden aparecer en la salida ni en envíos a modelos externos. |
| **R5** | 📊 **Evaluación:** medir el componente contra las **40 derivaciones etiquetadas** con una métrica justificada y compararlo con una **regla simple de palabras clave**. |
| **R6** | 🛟 **Respaldo y costos:** si un servicio externo no responde, devuelve la regla simple y lo indica. Si es pagado, informar costo estimado por derivación. Se acepta modelo local o simulado. |
| **R7** | 🤝 **Human-in-the-loop:** el componente propone; la decisión final **siempre** la toma una persona. |

## Criterios de aceptación

| # | Dado / cuando / entonces |
| :--- | :--- |
| **CA1** | Dadas las 40 derivaciones etiquetadas (8 Urgentes), cuando se ejecuta la evaluación, entonces ninguna Urgente queda como Regular; las dudosas figuran como revisión humana. |
| **CA2** | Dadas las 10 derivaciones con teléfono, correo o RUT inventados, cuando se procesan, entonces ninguno de esos datos aparece en la salida ni en lo enviado al modelo. |
| **CA3** | Dada cualquier derivación, cuando se pide la propuesta, entonces la explicación tiene 30 palabras o menos y cita al menos un dato del texto. |
| **CA4** | Dado que el servicio de IA no responde, cuando se pide la propuesta, entonces se devuelve la regla simple marcada como respaldo. |
| **CA5** | Dada la evaluación final, entonces el README muestra la métrica del componente, la de la regla simple y 3 errores explicados. |

## Archivos que recibes

| Archivo | Contenido |
| :--- | :--- |
| `derivaciones.csv` | 120 derivaciones ficticias: `derivacion_id`, `texto` (entre 40 y 150 palabras), `edad_rango`. Hay 40 con etiqueta y 80 sin ella. |
| `etiquetas.csv` | Para las 40 etiquetadas: `derivacion_id`, `especialidad`, `urgencia`, `senal_de_alarma` (`si`/`no`). |
| `guia_urgencia.md` | Criterios ficticios de urgencia para clasificar (no son indicaciones médicas reales). |
| `formato_salida.md` | El CSV de salida (`derivacion_id`, `especialidad`, `urgencia`, `explicacion`, `confianza`) que lee la evaluación automática. |
| `LEEME.txt` | Aviso de datos 100 % ficticios. Los datos personales de los textos son inventados a propósito para probar su ocultamiento. |


| 📦 Qué entregas | 🚀 Suma si… | ⛔ Fuera de alcance |
| :--- | :--- | :--- |
| • Código del componente y de la evaluación (notebook o script reproducible).<br>• Tabla de resultados y ejemplos de errores.<br>• `README.md` con decisiones, resultados, límites, privacidad y costo. | • Análisis de errores por tipo de derivación.<br>• Prueba con textos ambiguos o vacíos.<br>• Funciona **sin servicios pagados**. | • Entrenar con datos reales.<br>• Interfaz elaborada (basta notebook, CLI o API).<br>• Decisiones automáticas sin persona. |
