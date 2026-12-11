# Estimador CAG

Proyecto del máster de AI Engineering (LIDR). Recibe la transcripción de una reunión con un cliente y devuelve una estimación del proyecto (tareas, horas y coste) generada con un LLM.

Cada entrega está en su rama: `pre-session-02`, `pre-session-03`, etc. Cada una parte de la anterior. Las ramas `post-session-NN` tienen lo que se sumó en el directo.

## Cómo levantarlo

```bash
uv sync
cp .env.example .env   # completar las API keys
uv run uvicorn app.main:app --reload
```

Swagger queda en http://localhost:8000/docs.

## Tests

```bash
uv run pytest
uv run ruff check .
```

Ningún test llama al LLM de verdad, usan un proveedor falso.

## Sesión 08: pgvector y endpoint de búsqueda

Rama `pre-session-08`. Los chunks de la sesión 7 ahora se guardan en Postgres con pgvector y se buscan con SQL.

```bash
cp .env.example .env                                   # si no existe: compose lee la OPENAI_API_KEY de acá
docker compose up -d                                   # postgres + ai_service
docker compose run --rm ai_service alembic upgrade head
docker compose run --rm ai_service python scripts/ingest_sample.py
docker compose run --rm ai_service python query_examples.py
```

- `docker-compose.yml`: `pgvector/pgvector:pg16` con healthcheck; `ai_service` arranca cuando la base está lista.
- `alembic/versions/0001_initial_schema.py`: extensión `vector`, tablas `documents` y `chunks`, índices B-tree y GIN. `env.py` registra el tipo `vector` para que `alembic check` lo reconozca (da "No new upgrade operations detected").
- `POST /embeddings/ingest`: un presupuesto por request (`source_path`, `document_type`, `content`). Primero embebe todos los chunks en una sola llamada y después escribe el documento y sus chunks en una sola transacción. Si el embedder falla, no queda nada escrito. Si el `source_path` ya existe, devuelve 409 con el `document_id`.
- `POST /search`: embebe la consulta con el mismo modelo y ordena por `embedding <=> consulta`.
- Resultados en [`output_examples.txt`](output_examples.txt).

### Por qué así

**Dos tablas y no una.** Un presupuesto da N chunks. En una sola tabla, los datos del presupuesto se repetirían en cada fila y podrían quedar distintos entre sí. Con `documents` y `chunks` unidas por una foreign key con `ON DELETE CASCADE`, borrar un presupuesto borra sus chunks, y el 409 se resuelve mirando una sola fila.

**Metadata en JSONB y no en columnas.** Lo que es fijo y se usa siempre (tipo de documento, tipo de chunk, fechas) va en columnas tipadas. Lo que cambia según la fuente o lo que el chunker puede agregar más adelante (sector, stack, horas, complejidad, dependencias) va en JSONB con índice GIN. Así se puede filtrar por cualquier clave sin una migración nueva cada vez que aparece un campo. Las transcripciones, cuando entren, van a traer otros campos.

**Distancia coseno y no L2 ni producto interno.** Los vectores de OpenAI vienen con norma 1, así que los tres ordenan igual. Coseno se lee más fácil: similitud = 1 − distancia, que es lo que medí en el sanity check de la sesión 7. Y cuando se agregue el índice tiene que ser `vector_cosine_ops`, del mismo tipo que el operador `<=>`. Si no coinciden, Postgres ignora el índice sin avisar y recorre toda la tabla.

**Sin índice vectorial, a propósito.** Con 52 chunks el recorrido completo tarda 0,65 ms (`EXPLAIN ANALYZE`: `Seq Scan` + `top-N heapsort`). Casi todos los ~400 ms del endpoint son la llamada a OpenAI para embeber la consulta. Un índice HNSW acá solo agrega memoria y aproximación (recall menor a 100%) sin ganar nada. Además, este recorrido completo sirve de línea base para medir el índice en el directo.

### Qué muestran las cinco consultas

- La consulta directa encuentra el componente de OAuth a distancia 0,37. La reformulada, sin las mismas palabras, también lo pone primero (0,42): el embedding busca por significado.
- Los cuatro primeros resultados de las dos son componentes del mismo presupuesto (BUD-2024-001). Es el costo del encabezado del presupuesto padre en cada chunk: ayuda a dar contexto, pero acerca entre sí a los componentes hermanos.
- En la consulta de otro dominio (reservas de restaurante) nada baja de 0,57. Lo que aparece es "lo más parecido que hay" (turnos médicos, franjas de entrega), no un resultado relevante. Sin un umbral, el endpoint siempre devuelve k resultados aunque ninguno sirva.
- En la ambigua las cinco distancias quedan entre 0,61 y 0,63: no hay un resultado que gane.
- En la muy específica (monolito → microservicios con Kubernetes) todo queda arriba de 0,66, porque ningún presupuesto habla de eso. Con estos datos, el corte entre relevante y no relevante parece estar cerca de 0,5. Hay que calibrarlo con más consultas.

## Sesión 07: pipeline mínimo de embeddings y chunking

Rama `pre-session-07`. Módulo `app/embedding_pipeline/`: presupuesto JSON → chunks → vectores.

```bash
uv run uvicorn app.main:app --port 8000
curl -s localhost:8000/embeddings/ingest -H 'content-type: application/json' \
    -d "{\"budgets\": $(cat data/budgets_sample.json)}" | jq .stats
uv run python scripts/compare.py --text-a "Backend services" --text-b "API development"
```

En la sesión 8 el ingest pasó a recibir un presupuesto por request y guardarlo en la base: el `curl` de arriba vale para la rama `pre-session-07`.

- `chunker.py` — `JSONStructuralChunker`: un componente = un chunk. El texto lleva arriba el proyecto, sector y tecnología del presupuesto padre, porque un componente suelto no dice de qué proyecto es. Las horas, el año y la complejidad van en `metadata` para filtrar: los embeddings no entienden "más de 100 horas". Tokens contados con `tiktoken`.
- `embedder.py` — `OpenAIEmbedder` con `text-embedding-3-small`; `embed_many` manda los textos en lotes de 100 en una sola llamada cada uno.
- `router.py` — `POST /embeddings/ingest` devuelve los chunks con su vector y stats (presupuestos, chunks, tokens, costo estimado).
- `scripts/compare.py` — coseno entre dos textos, a mano sin numpy.
- Datos: `data/budgets_sample.json`, los 15 presupuestos del programa.

Con los 15 presupuestos salen 52 chunks, 3.606 tokens y un costo de USD 0,00007. El sanity check está en [`app/embedding_pipeline/SANITY_CHECK.md`](app/embedding_pipeline/SANITY_CHECK.md): la pareja "cercana" de la consigna dio 0,51 y no 0,6, porque usa otro vocabulario para el mismo tema. Dicho con las mismas palabras sube a 0,75.

## Sesión 06: stress test del CAG

Rama `pre-session-06`. No agrega producto: mide dónde se degrada el estimador. El reporte está en [`evals/stress/REPORT.md`](evals/stress/REPORT.md) y los datos en `evals/stress/results.csv`.

```bash
uv run uvicorn app.main:app --port 8000          # en otra terminal
uv run python -m evals.stress.run --http http://localhost:8000 \
    --scenarios growing,pivot,contradiction --attachment-sizes 0,5,20,50,100 --repeats 3
uv run python -m evals.stress.report evals/stress/results.csv
```

- Cada turno emite un único evento `turn_observed` con 13 campos (tokens, coste, latencia, ventana, anclas, resumen, caché, tier). También va en `GET /sessions/{id}` como `last_turn`.
- `evals/stress/scenarios.py`: tres conversaciones de 20 turnos (un proyecto que crece, uno que cambia de stack, uno que cambia el presupuesto), cada una con los hechos que se deberían recordar.
- `evals/stress/fixtures/build_pdfs.py`: PDFs sintéticos de 5 a 100 KB con tres requisitos plantados al principio, al medio y al final.
- `evals/stress/metrics.py`: `LatencyBudgetMetric`, `CostBudgetMetric` y `MemoryDriftMetric`, deterministas.

Resumen de lo que encontré: lo primero que se rompe es la latencia (el SLA de 10 s cae entre los turnos 9 y 11); la memoria pierde requisitos sin avisar en proyectos largos; y los adjuntos de más de 20.000 caracteres se truncan en silencio y hasta pueden recibir una respuesta equivocada de la caché semántica.

## Después de la clase 5: anclas, resumen, tier y evals

Rama `post-session-05`. Es lo que vimos en el directo de la sesión 5, llevado a mi repo. El Actor-Critic-Boss no lo porté (era opcional).

- **Compresión del historial** (`app/compression.py`): los turnos que salen de la ventana ya no se descartan. Si traen un compromiso duradero (presupuesto cerrado, NDA, alcance congelado, fecha límite) quedan textuales como **anclas**; el resto se pliega en un **resumen acumulativo** con una llamada al LLM. Las anclas se detectan con regex: gratis y determinista. Prefiero que se escape alguna a marcar de más, porque nunca se borran.
- **Tier** (`app/tier.py`): a quién le hablamos (`executive`, `pm`, `developer`, `default`). Se deduce con reglas en orden de precedencia o se fuerza con el campo `tier`. La respuesta dice qué regla ganó.
- **Caché semántica** (`app/services/semantic_cache.py`): en memoria, con embeddings de OpenAI y umbral 0,92. Solo aplica al primer turno de una sesión; con historial, que dos mensajes se parezcan no garantiza que la respuesta sirva. En clase se usó Redis Stack; acá no quise sumar infraestructura.
- **`GET /sessions/{id}`** ahora devuelve `message_count`, `anchors_count`, `summary_chars`, `anchors`, `summary`, `last_resolved_tier` y `last_tier_rule`.
- **Evals** (`evals/`): un dataset golden chico (6 casos) y dos métricas deterministas (`ContentRecallMetric`, `HoursBoundsMetric`) con el patrón `MetricResult`. Se corre con `uv run python -m evals.run`.

El prompt de un turno queda así: instrucciones + ejemplos + `<project_metadata>` + `<compromisos>` (anclas) + `<resumen_conversacion>` + `<audiencia>` (tier), y después la ventana de mensajes.

## Sesión 05: memoria conversacional y adjuntos

El estimador ahora mantiene una conversación: se puede refinar el alcance en varios turnos y adjuntar documentos.

```bash
SID=$(curl -s -X POST localhost:8000/api/v1/sessions | jq -r .session_id)
curl -s localhost:8000/api/v1/sessions/$SID/estimate \
  -F transcript="Quieren una app de reservas para 3 gimnasios" \
  -F project_type=mobile_app -F attachments=@especificacion.pdf
```

Un turno, paso a paso:

```mermaid
flowchart TD
    A[POST /sessions/id/estimate] --> B[Extraer texto de los adjuntos]
    B --> C[Armar el prompt con project_metadata]
    C --> D[Historial: últimos 6 turnos + mensaje nuevo]
    D --> E[LLM: estimación]
    E --> F[Guardar el turno en el historial]
    F --> G[LLM extractor: actualizar project_metadata]
    G --> H[Respuesta]
```

### Historial y memoria

Son dos cosas separadas (`app/sessions.py`):

- **Historial** (`ConversationHistory`): los mensajes que viajan al modelo. Ventana deslizante de `MAX_TURNS=6` pares user/assistant; los más viejos se descartan. El system prompt no se guarda, se regenera en cada turno.
- **Memoria** (`ProjectMetadata`): nombre del proyecto, tamaño de equipo, tecnologías y alcance. Va en el system prompt dentro de `<project_metadata>` en todos los turnos, así que no se pierde aunque el turno donde se dijo ya haya salido de la ventana.

Las sesiones viven en un diccionario en memoria. Se pierden si se reinicia el servicio; para esta fase alcanza.

### Adjuntos: camino B (extracción local)

Extraigo el texto en el servicio (`pypdf` para PDF, `python-docx` para Word) y lo concateno a la transcripción con `--- attachment: nombre.pdf ---`.

Elegí B porque funciona igual con OpenAI y con Anthropic (ya tengo el wrapper con fallback), puedo ver qué texto entra al prompt y es lo que voy a necesitar para el chunking de RAG. Lo que se pierde son las imágenes y los diagramas. Un PDF escaneado sin texto se rechaza con 415.

Límites: 10 MB por archivo, 20.000 caracteres por adjunto y 5 adjuntos por turno.

### Cómo extraigo el project_metadata

Con un LLM extractor: después de cada turno hago una segunda llamada que devuelve un JSON con los campos y lo valido con Pydantic (`app/services/conversation.py`).

Probé pensarlo con regex pero para nombres de proyecto y alcance en texto libre era muy frágil. La llamada extra cuesta unos USD 0,0002 por turno con gpt-4o-mini. Si falla, me quedo con el metadata anterior y el turno sigue.

Limitación: las tecnologías se acumulan, así que si el cliente quita algo (por ejemplo los pagos) la tecnología sigue en la lista. El cambio sí queda en `agreed_scope`.

### Prueba con tres turnos

| Turno | Mensaje | Total |
|---|---|---|
| 1 | App de reservas para GymFit + PDF de especificación | 168 h |
| 2 | "Equipo de dos, y sumamos un panel web" | 226 h |
| 3 | "Sacamos los pagos online" | 191 h |

Las tecnologías del turno 1 (Stripe, Firebase, Node.js) salieron del PDF.

### Tests de integración

`tests/integration/test_sessions_api.py`, con `httpx.AsyncClient`:

1. Dos turnos en la misma sesión: el metadata se actualiza y el segundo prompt ya trae el nombre del proyecto.
2. La misma transcripción con y sin PDF: la estimación cambia.
3. Ocho turnos: al modelo nunca le llegan más de `MAX_TURNS`.

## Sesión 04: del chat al formulario

El chat dejaba el prompt en manos del usuario. Ahora el cliente manda parámetros tipados y el prompt lo arma el backend.

- `app/schemas.py`: `EstimationRequest` con `description`, `project_type`, `detail_level` y `output_format` (enums).
- `app/prompts/estimation/v1/`: el prompt pasó de un f-string a templates Jinja2 (`system.j2`, `user.j2`, `examples.j2`). `loader.py` expone `render_estimation_prompt(request, version)`, que devuelve `(system, user)`.
- Las versiones no se editan: un cambio es una carpeta nueva. Hay un `v2/` (más conservador, 25% de contingencia) y se elige con `?prompt_version=v2`. La respuesta dice con qué versión se generó.
- `POST /api/v1/prompt/preview` muestra el prompt renderizado sin llamar al modelo. Me sirvió para depurar.
- El cliente de Streamlit ahora es un `st.form`.
- Tests del template en `tests/prompts/`: no llaman al modelo, solo comprueban que cada opción del formulario mete la instrucción que corresponde.

Algo que encontré probando: con los ejemplos al final del prompt, gpt-4o-mini copiaba el formato de los ejemplos e ignoraba `output_format`. Lo resolví poniendo las instrucciones de formato después de los ejemplos.

## Sesión 03: chat en Streamlit con streaming

```bash
uv run streamlit run streamlit_app.py   # con la API levantada en otra terminal
```

- `streamlit_app.py`: chat con historial en `st.session_state`. La respuesta se ve en streaming (`st.write_stream`). En el sidebar se ve el system prompt con los ejemplos y las métricas de la última llamada.
- `POST /api/v1/chat/stream` (desde la sesión 04 es `/estimate/stream`): devuelve la respuesta en NDJSON, un fragmento por línea y al final las métricas.
- `app/services/providers.py`: una interfaz común para OpenAI y Anthropic. Si el proveedor principal falla se usa el otro (en streaming solo si falla antes del primer token).
- `app/services/cache.py`: caché exact-match en memoria. Si llega la misma conversación no se vuelve a llamar al modelo.
- Logs con structlog: un evento `llm.call` por llamada con tokens, coste y latencia.

## Sesión 02: scaffolding con FastAPI y CAG

- `POST /api/v1/estimate` recibía `{"transcription": "..."}` (desde la sesión 04 recibe el formulario tipado) y devuelve la estimación con el modelo, el proveedor, los tokens y el coste.
- `GET /health`.
- El contexto es CAG: las estimaciones de ejemplo de `app/context/examples.py` van dentro del system prompt en cada llamada. No hay base de datos ni búsqueda.
- Se puede usar OpenAI o Anthropic cambiando `LLM_PROVIDER` y `LLM_MODEL` en el `.env`.

Para probar hay una transcripción en `fixtures/transcripcion_ejemplo.txt`.
