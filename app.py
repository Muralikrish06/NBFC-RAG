"""Chat with PDF documents. Start everything with ./run.sh"""

import asyncio
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import ollama
import streamlit as st

from nbfc_rag import client, samples
from nbfc_rag.agent import (Event, build_agent, instructions, load_model, load_tools, stream,
                            tools_for)
from nbfc_rag.config import CHAT_MODEL, MAX_UPLOAD_MB, MODEL_KEY, MODEL_URL

SERVER_DOWN = "The document server is not running. Stop the app and start it with `./run.sh`."

ASSETS = Path(__file__).parent / "assets"
AVATARS = {"user": ":material/person:", "assistant": ":material/smart_toy:"}
# Colours are in .streamlit/config.toml; this is only what a theme cannot set.
STYLE = """<style>
[data-testid="stMainBlockContainer"] {padding-top: 3.5rem;}
[class*="st-key-title"] {border-left: 5px solid #2F5BB7; padding-left: 1rem;}
[class*="st-key-title"] h1 {color: #263C73; font-size: 1.8rem; padding: 0;}
[class*="st-key-from-user"] [data-testid="stChatMessage"] {background: #E6EEFC;}
[class*="st-key-from-assistant"] [data-testid="stChatMessage"] {
    background: #FFFFFF; border: 1px solid #D3DEF2; padding: 1rem;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color: #D5E0F7; opacity: 1;}
[data-testid="stPopoverBody"] p {color: #FFFFFF;}
[data-testid="stPopoverBody"] button p {color: #1B2A4A; font-weight: 600;}
</style>"""


# Shared by all browser tabs


@dataclass
class Answer:
    """An answer being written. It continues when the screen is refreshed."""
    question: str
    status: str = "Reading your question..."
    result: Event | None = None
    error: Exception | None = None

    @property
    def done(self) -> bool:
        return bool(self.result or self.error)


@dataclass
class Background:
    """An event loop in its own thread; Streamlit itself is not async."""
    loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.new_event_loop)
    answers: dict[str, Answer] = field(default_factory=dict)  # by conversation
    sample_tasks: dict = field(default_factory=dict)
    viewed: str = ""  # document on screen; its sample questions are written first

    def run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)


@st.cache_resource
def background() -> Background:
    work = Background()
    threading.Thread(target=work.loop.run_forever, daemon=True).start()
    return work


@st.cache_resource
def agents() -> dict:
    return {}


async def get_agent(document: dict):
    made, document_id = agents(), document["document_id"]
    if document_id not in made:
        tools = tools_for(document, await load_tools())
        made[document_id] = build_agent(load_model(), tools, instructions(document),
                                        document["title"])
    return made[document_id]


def start_samples(document: dict) -> None:
    """Let the model write sample questions, unless that is done or under way."""
    document_id, work = document["document_id"], background()
    task = work.sample_tasks.get(document_id)
    if samples.finished(document_id) or (task and not task.done()):
        return
    if task and task.exception():
        return  # for example Ollama is down; the chat shows the reason
    passages = client.typical_passages(document_id)
    work.sample_tasks[document_id] = work.run(samples.write_samples(
        document, passages, load_model(),
        is_busy=lambda: (work.viewed != document_id
                         or any(not a.done for a in list(work.answers.values())))))


# Answering


async def write_answer(document: dict, conversation: str, current: Answer) -> None:
    try:
        agent = await get_agent(document)
        async for event in stream(agent, current.question, conversation):
            if event.kind == "tool":
                current.status = f"Searching the document: {event.text}"
            elif event.kind == "writing":
                current.status = "Writing the answer and checking it against the document..."
            elif event.kind == "redo":
                current.status = "The draft did not match the document. Trying again..."
            elif event.kind == "answer":
                current.result = event
    except Exception as error:
        current.error = error


def explain(error: Exception) -> str:
    """Check each service, to tell the user what to fix."""
    try:
        client.list_documents()
    except httpx.HTTPError:
        return SERVER_DOWN
    if MODEL_URL:
        try:
            reply = httpx.get(f"{MODEL_URL}/models", timeout=10,
                              headers={"Authorization": f"Bearer {MODEL_KEY or 'none'}"})
        except httpx.HTTPError:
            return "The model server cannot be reached. Check the network, then ask again."
        if reply.status_code in (401, 403):
            return "The model server refused the key. Check `model-server.env`."
        if reply.is_error:
            return f"The model server has a problem (HTTP {reply.status_code}). Try again later."
        if CHAT_MODEL not in [m["id"] for m in reply.json()["data"]]:
            return f"The model server no longer offers `{CHAT_MODEL}`. Check `model-server.env`."
        return f"Something went wrong ({type(error).__name__}). Please ask again."
    try:
        installed = [m.model for m in ollama.Client(timeout=5).list().models]
    except Exception:
        return "Ollama is not running. Start it with `ollama serve`, then ask again."
    if CHAT_MODEL not in installed:
        return f"The language model is missing. Install it with `ollama pull {CHAT_MODEL}`."
    return f"Something went wrong ({type(error).__name__}). Please ask again."


def plain(text: str) -> str:
    """Show document text as it is, without Markdown changing it."""
    return re.sub(r"([\\`*_#\[\]$~<>|])", r"\\\1", text).replace("\n", "  \n")


def safe(answer: str) -> str:
    """Keep the answer's formatting, but never load pictures or show HTML."""
    return answer.replace("![", "[").replace("<", "\\<").replace("$", "\\$")


def show_source(source: dict[str, str]) -> None:
    st.markdown(f"**{source['citation']}**")
    st.markdown(plain(source["text"]))


def bubble(role: str, number: int | str):
    """A chat message in the colours of its sender."""
    return st.container(key=f"from-{role}-{number}").chat_message(role, avatar=AVATARS[role])


def show_message(message: dict, number: int) -> None:
    with bubble(message["role"], number):
        if message.get("error"):
            st.error(message["error"])
        st.markdown(plain(message["text"]) if message["role"] == "user" else safe(message["text"]))
        if message.get("sources"):
            with st.expander(f"Source text ({len(message['sources'])})",
                             icon=":material/menu_book:"):
                for source in message["sources"]:
                    show_source(source)


# Screen


def new_conversation(document_id: str) -> None:
    st.session_state.chats[document_id] = {"id": str(uuid.uuid4()), "messages": []}


def ask(question: str) -> None:
    st.session_state.question = question


def receive_upload() -> None:
    file = st.session_state[f"upload-{st.session_state.uploads}"]
    if file is None:
        return
    try:
        st.session_state.selected = client.upload(file.getvalue(), file.name)
    except client.ServerError as error:
        st.session_state.notice = str(error)
    except httpx.HTTPError:
        st.session_state.notice = SERVER_DOWN
    st.session_state.uploads += 1  # gives an empty upload box


def remove(document_id: str) -> None:
    try:
        client.delete(document_id)
        st.session_state.chats.pop(document_id, None)
        background().sample_tasks.pop(document_id, None)
        agents().pop(document_id, None)
    except client.ServerError as error:
        st.session_state.notice = str(error)


def sidebar(documents: list[dict]) -> dict:
    icons = {"ready": ":material/description:", "processing": ":material/hourglass_top:",
             "failed": ":material/error:"}
    by_id = {d["document_id"]: d for d in documents}
    if st.session_state.get("selected") not in by_id:
        st.session_state.selected = documents[0]["document_id"]
    with st.sidebar:
        st.header("Chat with a PDF")
        st.file_uploader(f"Upload a PDF (up to {MAX_UPLOAD_MB} MB)", type="pdf",
                         key=f"upload-{st.session_state.uploads}", on_change=receive_upload)
        if notice := st.session_state.pop("notice", None):
            st.error(notice)
        # A new key after each change of the list, so the right entry is marked.
        st.session_state.selected = st.radio(
            "Your documents", list(by_id), index=list(by_id).index(st.session_state.selected),
            key=f"documents-{st.session_state.uploads}-{'|'.join(by_id)}",
            format_func=lambda i: f"{icons[by_id[i]['status']]} {plain(by_id[i]['title'])}")
        document = by_id[st.session_state.selected]
        document_id = document["document_id"]
        if document["status"] == "ready":
            st.button("New conversation", on_click=new_conversation, args=(document_id,),
                      icon=":material/add_comment:", width="stretch")
        if document["kind"] != "rbi" and document["status"] != "processing":
            with st.popover("Delete this document", icon=":material/delete:",
                            width="stretch"):
                st.write("This removes the PDF and its index from this computer.")
                st.button("Yes, delete it", on_click=remove, args=(document_id,), type="primary")
        if MODEL_URL:
            place = (f"on the server {httpx.URL(MODEL_URL).host}. Your questions and parts of "
                     "the document are sent there.")
        else:
            place = "running on this computer. An answer usually takes 30 to 90 seconds."
        st.caption(f"Model: {CHAT_MODEL}, {place} Check the source text before relying on an "
                   "answer.")
    return document


@st.fragment(run_every=1)
def show_progress(document_id: str) -> None:
    current = next((d for d in client.list_documents() if d["document_id"] == document_id), None)
    if not current or current["status"] != "processing":
        st.rerun()
    st.info("Preparing your document. The chat opens when it is ready.")
    st.progress(current["progress"], text=f"{current['stage']}... {current['progress']:.0%}")


def show_samples(document: dict) -> None:
    document_id = document["document_id"]
    found, done = samples.load(document_id), samples.finished(document_id)
    if not found and done:
        return
    for number, sample in enumerate(found):
        with st.expander(plain(sample["question"]), icon=":material/help:"):
            st.markdown(f"{plain(sample['answer'])} \\[{sample['citation']}\\]")
            st.button("Ask this in the chat", key=f"sample-{document_id}-{number}",
                      on_click=ask, args=(sample["question"],), icon=":material/send:",
                      type="primary")
            st.caption("Written by the AI from this text:")
            show_source(sample)
    if not done:
        task = background().sample_tasks.get(document_id)
        if task and task.done() and task.exception():
            st.caption("Sample questions could not be written: " + explain(task.exception()))
        else:
            st.caption("⏳ Writing sample questions. You can already ask your own.")


@st.fragment(run_every=3)
def show_samples_live(document: dict) -> None:
    if samples.finished(document["document_id"]):
        st.rerun()
    show_samples(document)


@st.fragment(run_every=0.5)
def show_answer_live(current: Answer) -> None:
    if current.done:
        st.rerun()
    with bubble("assistant", "live"):
        st.status(current.status)


def chat(document: dict) -> None:
    document_id, work = document["document_id"], background()
    if document_id not in st.session_state.chats:
        new_conversation(document_id)
    conversation = st.session_state.chats[document_id]
    messages, key = conversation["messages"], conversation["id"]
    work.viewed = document_id

    current = work.answers.get(key)
    if current and current.done:
        work.answers.pop(key)
        if current.error:
            messages.append({"role": "assistant", "text": "", "error": explain(current.error)})
        else:
            messages.append({"role": "assistant", "text": current.result.text,
                             "sources": current.result.sources})
        current = None

    typed = st.chat_input("Ask about this document", max_chars=1000, disabled=bool(current))
    question = typed or st.session_state.pop("question", None)
    if question and not current:
        messages.append({"role": "user", "text": question})
        work.answers[key] = Answer(question)
        work.run(write_answer(document, key, work.answers[key]))
        st.rerun()

    if document["warning"]:
        st.warning(document["warning"])
    start_samples(document)
    if not samples.finished(document_id) or samples.load(document_id):
        # Open at first, folded away once the chat has started.
        with st.expander("Sample questions and answers", expanded=not messages,
                         icon=":material/lightbulb:", key=f"samples-{key}-{bool(messages)}"):
            if samples.finished(document_id):
                show_samples(document)
            else:
                show_samples_live(document)
    for number, message in enumerate(messages):
        show_message(message, number)
    if current:
        show_answer_live(current)


st.set_page_config(page_title="Chat with a PDF", page_icon=str(ASSETS / "icon.png"))
st.logo(str(ASSETS / "logo.png"), size="large")
st.html(STYLE)
st.session_state.setdefault("chats", {})
st.session_state.setdefault("uploads", 0)
try:
    all_documents = client.list_documents()
except httpx.HTTPError:
    st.error(SERVER_DOWN)
    st.stop()
if not all_documents:
    with st.sidebar:
        st.file_uploader("Upload a PDF", type="pdf", key=f"upload-{st.session_state.uploads}",
                         on_change=receive_upload)
    st.title("Upload a PDF to start")
    st.stop()

selected = sidebar(all_documents)
with st.container(key="title", gap="small"):
    st.title(plain(selected["title"]), anchor=False)
    if selected["status"] == "ready":
        st.markdown(f":blue[:material/check_circle:] Your chatbot is ready. It has read "
                    f"{selected['pages']} pages.")
if selected["status"] == "processing":
    show_progress(selected["document_id"])
elif selected["status"] == "failed":
    st.error(selected["error"])
    st.write("You can delete this entry on the left and upload another PDF.")
else:
    chat(selected)
