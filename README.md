# Chat con tu PDF (RAG) — Sistema Web

Aplicación web tipo **“Chat with your PDF”**: el usuario sube un PDF, el sistema lo procesa (extracción de texto → chunking → embeddings → vector store) y luego permite **hacer preguntas** y recibir **respuestas basadas en contexto recuperado** (RAG).

## Qué demuestra esta tarea

- **LLMs** para generar respuestas.
- **Embeddings**: textos y preguntas se convierten a vectores.
- **Vectores / Vector Store**: almacenamiento y búsqueda por similitud.
- **Semantic Search**: recuperación de los *top-k* fragmentos relevantes.
- **Recuperación de contexto**: el LLM responde usando solo lo recuperado.
- **UI web**: carga de PDF, procesamiento, chat, y visualización de fragmentos.

## Arquitectura (pipeline RAG)

1. **Carga del PDF** (UI)
2. **Extracción de texto** con `pypdf`
3. **Chunking** con `RecursiveCharacterTextSplitter` (`langchain-text-splitters`)
4. **Embeddings** con OpenAI (ej. `text-embedding-3-small`)
5. **Vector Store local**: FAISS si está disponible; si no, búsqueda exacta con NumPy (funciona en Windows)
6. **Semantic Search**: top-k por similitud (coseno)
7. **Contexto recuperado** → **LLM** responde sin inventar
8. **UI** muestra respuesta y los chunks recuperados

## Tecnologías

- Python 3.10+
- Streamlit (UI web)
- pypdf (PDF → texto)
- langchain-text-splitters (chunking)
- OpenAI API (embeddings + LLM)
- Vector store local: FAISS / NumPy

## Cómo ejecutar

1) Crear entorno e instalar dependencias:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2) Configurar API key:

- Copia `.env.example` a `.env`
- Coloca tu `OPENAI_API_KEY`

3) Ejecutar la app:

```bash
python -m streamlit run app.py
```

## Uso (desde la UI)

1. **Sube** un PDF.
2. Clic en **Procesar PDF**.
3. Escribe una **pregunta** sobre el documento.
4. Observa:
   - la **respuesta** del asistente,
   - los **top-k fragmentos recuperados** (con página y score),
   - una **vista previa** del PDF.

## Notas importantes

- cuando el LLM se llama o como tipo pdf se puede llegar a complicar o lo devuelve como tipo texto entonces es necesario implementar un sistema OCR que en esta version no esta disponible.
- La app evita responder con el LLM si la similitud del mejor chunk es baja (umbral configurable) para reducir alucinaciones.

  ## preguntas para el pdf
  - ¿Qué elementos son indispensables para que un documento sea considerado un título de crédito válido?
  - ¿Cuáles son las consecuencias legales y plazos de presentación de un cheque para su pago?
    
