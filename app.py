from __future__ import annotations

import base64
import os
import time
from typing import Any

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from openai import OpenAI

from rag import VectorStore, chunk_pages, embed_query, embed_texts, extract_pdf_pages
from rag.pdf_utils import pdf_stats


load_dotenv()


APP_TITLE = "Chat con tu PDF (RAG)"


def _inject_css() -> None:
    st.markdown(
        """
        <style>
          .stApp {
            background:
              radial-gradient(900px 600px at 10% 10%, rgba(124,92,255,0.22), transparent 60%),
              radial-gradient(800px 500px at 90% 20%, rgba(0,220,255,0.14), transparent 55%),
              radial-gradient(900px 700px at 50% 100%, rgba(255,76,166,0.12), transparent 55%),
              linear-gradient(180deg, #070914 0%, #050713 60%, #040511 100%);
          }
          [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(15,22,48,0.90) 0%, rgba(8,10,20,0.90) 100%);
            border-right: 1px solid rgba(124,92,255,0.18);
          }
          .glass {
            border: 1px solid rgba(124,92,255,0.20);
            background: rgba(15,22,48,0.55);
            box-shadow: 0 10px 30px rgba(0,0,0,0.35);
            border-radius: 16px;
            padding: 14px 16px;
          }
          .chip {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid rgba(233,236,255,0.18);
            background: rgba(255,255,255,0.06);
            margin-right: 8px;
            font-size: 12px;
          }
          .kpi {
            display: inline-block;
            padding: 10px 12px;
            border-radius: 14px;
            border: 1px solid rgba(233,236,255,0.12);
            background: rgba(255,255,255,0.05);
          }
          .kpi b { font-size: 18px; }
          .stButton > button {
            border: 1px solid rgba(124,92,255,0.35) !important;
            background: linear-gradient(90deg, rgba(124,92,255,0.92), rgba(255,76,166,0.76)) !important;
            color: #0b0d1b !important;
            font-weight: 700 !important;
            border-radius: 14px !important;
            padding: 0.55rem 1.0rem !important;
          }
          .stButton > button:hover {
            filter: brightness(1.05);
            transform: translateY(-1px);
          }
          a { color: #B9B2FF; }
          code { background: rgba(255,255,255,0.06) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _get_api_key() -> str:
    key = st.session_state.get("api_key") or os.getenv("OPENAI_API_KEY") or ""
    return str(key).strip()


def _client() -> OpenAI:
    return OpenAI(api_key=_get_api_key())


def _llm_answer(client: OpenAI, model: str, question: str, retrieved: list[dict]) -> str:
    context_blocks = []
    for i, r in enumerate(retrieved, start=1):
        meta = r.get("metadata") or {}
        page = meta.get("page", "?")
        text = (r.get("text") or "").strip()
        context_blocks.append(f"[{i}] (p. {page}) {text}")
    context = "\n\n".join(context_blocks)

    system = (
        "Eres un asistente que responde SOLO usando el CONTEXTO proporcionado del PDF. "
        "Si el contexto no es suficiente para responder con seguridad, di claramente que no hay suficiente información en el PDF. "
        "No inventes datos. Responde en español y, cuando uses una idea del contexto, cita así: [1], [2], etc."
    )
    user = f"CONTEXTO (fragmentos del PDF):\n{context}\n\nPREGUNTA:\n{question}\n\nRESPUESTA:"

    # Compatibilidad: Responses API (nuevo) o Chat Completions (clásico)
    if hasattr(client, "responses"):
        try:
            resp = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.2,
            )
            text = getattr(resp, "output_text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
        except Exception:
            pass

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()


def _pdf_preview(pdf_bytes: bytes) -> None:
    b64 = base64.b64encode(pdf_bytes).decode("utf-8")
    html = f"""
    <div class="glass" style="padding:12px">
      <iframe
        src="data:application/pdf;base64,{b64}"
        width="100%"
        height="540"
        style="border: 1px solid rgba(233,236,255,0.12); border-radius: 14px;"
      ></iframe>
    </div>
    """
    components.html(html, height=580)


def _init_state() -> None:
    st.session_state.setdefault("processed", False)
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("last_retrieved", [])
    st.session_state.setdefault("api_key", os.getenv("OPENAI_API_KEY", ""))


def _reset_for_new_pdf() -> None:
    st.session_state["processed"] = False
    st.session_state["chat"] = []
    st.session_state["last_retrieved"] = []
    st.session_state.pop("vectorstore", None)
    st.session_state.pop("chunks", None)
    st.session_state.pop("pdf_bytes", None)
    st.session_state.pop("pdf_name", None)
    st.session_state.pop("embed_model", None)


st.set_page_config(page_title=APP_TITLE, layout="wide")
_init_state()
_inject_css()


st.markdown(f"<div class='glass'><h2 style='margin:0'>{APP_TITLE}</h2>"
            "<div style='opacity:.85'>Sube un PDF, se procesa (texto → chunks → embeddings → vector store) y luego preguntas con RAG.</div></div>",
            unsafe_allow_html=True)


with st.sidebar:
    st.markdown("### Configuración")
    st.text_input("OpenAI API Key", type="password", key="api_key", help="Se guarda solo en esta sesión del navegador.")

    embed_model = st.selectbox(
        "Modelo de embeddings",
        ["text-embedding-3-small", "text-embedding-3-large"],
        index=0,
        help="Convierte chunks y preguntas en vectores para búsqueda semántica.",
    )
    llm_model = st.selectbox(
        "Modelo LLM",
        ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini"],
        index=0,
        help="Modelo que redacta la respuesta usando el contexto recuperado.",
    )

    st.markdown("---")
    st.markdown("### Retrieval")
    top_k = st.slider("Top-k chunks", 2, 10, 4, 1)
    sim_threshold = st.slider(
        "Umbral mínimo de similitud",
        0.0,
        0.9,
        0.25,
        0.01,
        help="Si el chunk más similar está por debajo, la app no responde con el LLM (evita alucinaciones).",
    )

    st.markdown("---")
    st.markdown("### Chunking")
    chunk_size = st.slider("Tamaño de chunk (chars)", 300, 2500, 1200, 50)
    chunk_overlap = st.slider("Overlap (chars)", 0, 600, 200, 10)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Nuevo PDF", use_container_width=True):
            _reset_for_new_pdf()
    with col_b:
        if st.button("Limpiar chat", use_container_width=True):
            st.session_state["chat"] = []
            st.session_state["last_retrieved"] = []


st.markdown("")

uploaded = st.file_uploader("Sube tu archivo PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None and not st.session_state.get("processed"):
    st.session_state["pdf_bytes"] = uploaded.read()
    st.session_state["pdf_name"] = uploaded.name


col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("<div class='glass'>"
                "<div style='font-weight:700; font-size:16px'>1) Carga y procesamiento</div>"
                "<div style='opacity:.85'>Extrae texto con <code>pypdf</code>, hace chunking y crea embeddings.</div>"
                "</div>", unsafe_allow_html=True)

    if st.session_state.get("pdf_bytes") and not st.session_state.get("processed"):
        if not _get_api_key():
            st.error("Falta `OPENAI_API_KEY`. Ponla en la barra lateral o en `.env`.")
        else:
            if st.button("Procesar PDF", use_container_width=True):
                pdf_bytes: bytes = st.session_state["pdf_bytes"]
                progress = st.progress(0, text="Iniciando…")
                try:
                    progress.progress(10, text="Extrayendo texto del PDF…")
                    pages = extract_pdf_pages(pdf_bytes)
                    stats = pdf_stats(pages)
                    if stats["pages_with_text"] == 0:
                        st.error("No se encontró texto en el PDF. Si es un PDF escaneado, necesitarías OCR.")
                        progress.empty()
                    else:
                        progress.progress(30, text="Dividiendo en chunks…")
                        chunks = chunk_pages(
                            pages,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                        )
                        if not chunks:
                            st.error("No se pudieron crear chunks (texto vacío).")
                            progress.empty()
                        else:
                            progress.progress(55, text="Generando embeddings (OpenAI)…")
                            client = _client()
                            texts = [c["text"] for c in chunks]
                            vectors = embed_texts(client, model=embed_model, texts=texts, batch_size=64)
                            if vectors.size == 0:
                                st.error("Falló la generación de embeddings.")
                                progress.empty()
                            else:
                                progress.progress(80, text="Creando vector store local…")
                                vs = VectorStore(dim=int(vectors.shape[1]))
                                vs.add(vectors)
                                st.session_state["vectorstore"] = vs
                                st.session_state["chunks"] = chunks
                                st.session_state["embed_model"] = embed_model
                                st.session_state["processed"] = True
                                st.toast("PDF procesado. Ya puedes preguntar.")
                                progress.progress(100, text="Listo.")
                                time.sleep(0.2)
                                progress.empty()
                except Exception as e:
                    progress.empty()
                    st.exception(e)
    elif st.session_state.get("processed"):
        pdf_name = st.session_state.get("pdf_name", "PDF")
        chunks = st.session_state.get("chunks") or []
        vs: VectorStore = st.session_state.get("vectorstore")
        embed_used = st.session_state.get("embed_model", "?")
        st.markdown(
            f"<div class='glass'>"
            f"<span class='chip'>Archivo: <b>{pdf_name}</b></span>"
            f"<span class='chip'>Chunks: <b>{len(chunks)}</b></span>"
            f"<span class='chip'>Vector store: <b>{vs.backend}</b></span>"
            f"<span class='chip'>Embeddings: <b>{embed_used}</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Sube un PDF para iniciar.")

with col2:
    st.markdown("<div class='glass'>"
                "<div style='font-weight:700; font-size:16px'>2) Preguntas y respuestas (RAG)</div>"
                "<div style='opacity:.85'>Se recuperan los <b>top-k</b> chunks más similares y el LLM responde solo con ese contexto.</div>"
                "</div>", unsafe_allow_html=True)

    for msg in st.session_state.get("chat", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


question = st.chat_input("Escribe una pregunta sobre el PDF…")

if question:
    if not st.session_state.get("processed"):
        st.warning("Primero procesa un PDF.")
    elif not _get_api_key():
        st.error("Falta `OPENAI_API_KEY`.")
    else:
        st.session_state["chat"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        chunks: list[dict] = st.session_state.get("chunks") or []
        vs: VectorStore = st.session_state.get("vectorstore")
        client = _client()

        with st.chat_message("assistant"):
            with st.spinner("Buscando contexto y generando respuesta…"):
                q_vec = embed_query(client, model=st.session_state.get("embed_model"), text=question)
                results = vs.search(q_vec, k=int(top_k))

                retrieved = []
                for r in results:
                    ch = chunks[r.idx]
                    retrieved.append(
                        {
                            "text": ch["text"],
                            "metadata": ch["metadata"],
                            "score": float(r.score),
                        }
                    )

                st.session_state["last_retrieved"] = retrieved

                best = retrieved[0]["score"] if retrieved else -1.0
                if not retrieved or best < float(sim_threshold):
                    answer = (
                        "No encontré suficiente contexto en el PDF para responder con seguridad. "
                        "Intenta reformular la pregunta o subir un PDF que contenga esa información."
                    )
                else:
                    answer = _llm_answer(client, model=llm_model, question=question, retrieved=retrieved)

                st.markdown(answer)
                st.session_state["chat"].append({"role": "assistant", "content": answer})


if st.session_state.get("processed"):
    st.markdown("")
    tabs = st.tabs(["Fragmentos recuperados", "Vista previa del PDF"])

    with tabs[0]:
        retrieved = st.session_state.get("last_retrieved") or []
        if not retrieved:
            st.info("Aún no hay fragmentos recuperados. Haz una pregunta.")
        else:
            for i, r in enumerate(retrieved, start=1):
                meta = r.get("metadata") or {}
                page = meta.get("page", "?")
                score = float(r.get("score", 0.0))
                header = f"[{i}] p. {page} • similitud: {score:.3f}"
                with st.expander(header, expanded=(i == 1)):
                    st.write(r.get("text", ""))

    with tabs[1]:
        pdf_bytes = st.session_state.get("pdf_bytes")
        if pdf_bytes:
            _pdf_preview(pdf_bytes)
