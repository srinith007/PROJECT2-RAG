"""Personal Document Assistant — local Streamlit interface."""
import os
import time

import httpx
import streamlit as st

import rag

TITLE = "Personal Document Assistant"
st.set_page_config(page_title=TITLE, page_icon=":material/description:")
rag.load_dotenv(rag.ROOT / ".env")


def render(turn):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        # Plain text prevents links or external images from untrusted excerpts.
        st.text(turn["answer"])
        st.caption(f"{turn['mode']} · {turn['seconds']:.1f} s")
        with st.expander("Inspect retrieved passages"):
            with st.container(height=260, border=False, autoscroll=False):
                render_passages(turn["chunks"])


def render_passages(chunks):
    for chunk in chunks:
        st.markdown(f"**{chunk['source']}**")
        if chunk["source"].startswith("Doc "):
            number = int(chunk["source"].split()[1])
            st.text(list(state.documents)[number - 1])
        st.text(chunk["text"])


state = st.session_state
state.setdefault("view", "Chat")
state.setdefault("history", [])
def set_selection(names):
    state.selected_files = names
    state.file_buttons = names



def navigate(view):
    state.view = view
    state.pop("inventory", None)
    state.pop("counts", None)


def select_document():
    upload = state.new_file
    if upload is None:
        return
    data = upload.getvalue()
    try:
        rag.extract(upload.name, data)
        saved = rag.save_document(upload.name, data)
    except UnicodeDecodeError:
        state.upload_error = "Save this text file as UTF-8 and upload it again."
        return
    except Exception:
        state.upload_error = "Cannot save this file. Check the filename, file format and readable text."
        return
    set_selection([label for label, path in rag.library().items() if path == saved])
    navigate("Chat")


def inventory(files):
    snapshot = {}
    for name, path in files.items():
        try:
            records = rag.extract(path.name, path.read_bytes())
            snapshot[name] = (rag.namespace_for(records), len(records))
        except Exception:
            snapshot[name] = (None, 0)
    return snapshot


def describe_status(ns, total, counts):
    if not ns:
        return "Unreadable"
    if counts is None:
        return f"Status unavailable · {total} chunks"
    stored = counts.get(ns, 0)
    label = "Embedded" if stored == total else "Partially embedded" if stored else "Yet to embed"
    return f"{label} · {stored}/{total}"


def embed_selected(names, files):
    failures = []
    progress = st.progress(0, text="Preparing selected documents…")
    try:
        with rag.Pinecone() as client:
            for i, name in enumerate(names, 1):
                try:
                    path = files[name]
                    records = rag.extract(path.name, path.read_bytes())
                    if rag.namespace_for(records) != state.inventory[name][0]:
                        raise ValueError("Document changed")
                    rag.prepare(client, records)
                except Exception:
                    failures.append(name)
                progress.progress(i / len(names), text=f"Checked {i} of {len(names)}")
    except Exception:
        failures = names
    state.embed_result = failures
    state.pop("counts", None)
    state.pop("inventory", None)
    st.rerun()


def upload_library(files):
    if st.button("Refresh status", icon=":material/refresh:"):
        state.pop("counts", None)
        state.pop("inventory", None)
    if "inventory" not in state or list(state.inventory) != list(files):
        state.inventory = inventory(files)
    if "counts" not in state:
        try:
            with st.spinner("Checking Pinecone…"):
                state.counts = rag.stored_counts() if os.getenv("PINECONE_API_KEY") else None
        except Exception:
            state.counts = None
    if "embed_result" in state:
        failures = state.pop("embed_result")
        if failures:
            st.warning("Could not confirm embedding for these files. Refresh to check again.")
            st.text(", ".join(failures))
        else:
            st.success("Selected documents are embedded.")
    counts = state.counts
    if counts is None:
        st.warning("Cannot check Pinecone. Verify the connection and API key, then refresh.")
    pending = []
    rows = []
    for name, (ns, total) in state.inventory.items():
        key = f"embed-{name}-{ns}"
        enabled = bool(ns and counts is not None and counts.get(ns, 0) != total)
        if enabled:
            pending.append(key)
        else:
            state[key] = False
        rows.append((name, describe_status(ns, total, counts), key, enabled))
    with st.container(horizontal=True):
        if st.button("Select pending", disabled=not pending):
            for key in pending:
                state[key] = True
        if st.button("Clear selection", disabled=not pending):
            for key in pending:
                state[key] = False
    chosen = []
    with st.container(height=240, border=True, autoscroll=False):
        for name, status, key, enabled in rows:
            if st.checkbox(f"{name}  ({status})", key=key, disabled=not enabled) and enabled:
                chosen.append(name)
    st.caption("Counts show stored vectors / local chunks. Embed selected sends extracted text "
               "to Pinecone for storage.")
    if st.button(f"Embed selected ({len(chosen)})", type="primary", disabled=not chosen):
        embed_selected(chosen, files)


st.title(TITLE, anchor=False)
with st.bottom:
    composer = st.container()
    with st.container(horizontal=True, wrap=False, key="navigation"):
        for view, icon in [("Chat", "chat_bubble"), ("Upload", "upload_file")]:
            st.button(view, icon=f":material/{icon}:", width="stretch",
                      type="primary" if state.view == view else "secondary",
                      on_click=navigate, args=(view,))

files = rag.library()
if state.view == "Upload":
    st.subheader("Add a document", anchor=False)
    st.write("Uploads stay in private/documents/ for future chats. "
             "A different file with the same name is saved as a new version.")
    st.file_uploader("Choose a file", type=list(rag.FORMATS), max_upload_size=20,
                     key="new_file", on_change=select_document, label_visibility="collapsed")
    if "upload_error" in state:
        st.error(state.pop("upload_error"))
    st.caption("Remove local files in private/documents/. Removing a local file "
               "does not delete previously indexed passages from Pinecone.")
    st.subheader("Available documents", anchor=False)
    upload_library(files)
    st.stop()

if not files:
    st.info("Choose Upload to add your first document.")
    st.stop()

if "selected_files" not in state:
    set_selection([next(iter(files))])
if "file_buttons" not in state or any(name not in files for name in state.file_buttons):
    set_selection([name for name in state.selected_files if name in files])

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("**Chat with**")
    st.button("Select all", on_click=set_selection, args=(list(files),), type="tertiary")
    st.button("Clear selection", on_click=set_selection, args=([],), type="tertiary")
with st.container(height=144, border=True, autoscroll=False, key="document_picker"):
    state.selected_files = st.pills("Documents", list(files), selection_mode="multi",
                                    key="file_buttons", label_visibility="collapsed")
selected = {name: path for name, path in files.items() if name in state.selected_files}
if not selected:
    st.caption("Select one or more documents to start chatting.")
    st.stop()
identity = tuple((name, str(path), path.stat().st_mtime_ns, path.stat().st_size)
                 for name, path in selected.items())
if state.get("identity") != identity:
    if "client" in state:
        state.pop("client").close()
    state.connections = {}
    state.history = []
    state.pop("documents", None)
    state.identity = identity

if "documents" not in state:
    documents = {}
    try:
        for name, path in selected.items():
            documents[name] = rag.extract(path.name, path.read_bytes())
    except Exception:
        st.error("A selected file could not be read. Select another document or check this file.")
        st.text(name)
        st.stop()
    state.documents = documents

documents = state.documents
st.caption(f"{len(documents)} of {len(files)} selected")
with st.expander("Chat settings", icon=":material/tune:"):
    choices = ["Hybrid", "Dense", "Sparse (BM25 Plus)"]
    mode = st.radio("Search method", choices, horizontal=True,
                    index=choices.index(state.get("search_mode", "Hybrid")),
                    key="method", help="Dense matches meaning. Sparse matches keywords. Hybrid combines both.")
    state.search_mode = mode
    if st.button("Clear chat", icon=":material/delete_sweep:"):
        state.history = []

method = mode.split()[0].lower()
if method == "sparse":
    st.caption("Sparse search runs locally. OpenRouter receives your question and up to three "
               "keyword matches per document. No matches means no external call.")
else:
    st.caption("Pinecone stores selected text and receives your question. OpenRouter receives "
               "your question and up to three passages per document.")

for turn in state.history:
    render(turn)

with composer:
    question = st.chat_input("Ask about your selection", max_chars=1000)
if not state.history:
    st.caption("Try a question")
    for sample in ["What is the main topic?", "Which dates or deadlines are mentioned?",
                   "What actions does the document recommend?"]:
        if st.button(sample):
            question = sample

if question and question.strip():
    if method != "sparse" and not os.getenv("PINECONE_API_KEY"):
        st.error("Set the Pinecone key for Dense or Hybrid search.")
        st.stop()
    started = time.perf_counter()
    stage = "Local keyword search" if method == "sparse" else "Pinecone retrieval"
    try:
        with st.spinner("Finding relevant passages…"):
            if method != "sparse" and "client" not in state:
                state.client = rag.Pinecone()
            chunks = rag.retrieve_selected(state.get("client"), documents, question, method,
                                           state.connections)
        if chunks and not os.getenv("OPENROUTER_API_KEY"):
            st.error("Set the OpenRouter key to generate answers.")
            st.stop()
        stage = "OpenRouter generation"
        with st.spinner("Writing a cited answer…"):
            result = rag.answer(question, chunks)
    except httpx.HTTPStatusError as exc:
        st.error(f"{stage} returned HTTP {exc.response.status_code}. Check credentials and quota.")
    except Exception as exc:
        st.error(f"{stage} failed ({type(exc).__name__}). Check connectivity and try again.")
    else:
        state.history.append(dict(question=question, answer=result, chunks=chunks,
                                  mode=mode, seconds=time.perf_counter() - started))
        st.rerun()
