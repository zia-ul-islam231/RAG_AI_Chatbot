"""Irshad — Premium AI PDF Chat Assistant."""

from __future__ import annotations

import asyncio
import os
import tempfile
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from streamlit_mic_recorder import mic_recorder

from zia_pdf_processing import build_knowledge_base
from hazza_rag import RAGAssistant

load_dotenv()

st.set_page_config(
    page_title="Chat with Kiwi 🥝",
    page_icon="🥝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- PREMIUM DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(ellipse at top left, #172653 0%, #0B1020 48%, #090D19 100%);
    color: #F8FAFC;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111A32, #0B1020);
    border-right: 1px solid #29385C;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.hero {
    background: linear-gradient(120deg, #183B70, #49318A 55%, #164B78);
    border: 1px solid #5368A5;
    border-radius: 25px;
    padding: 32px;
    margin: 12px 0 25px;
    box-shadow: 0 15px 45px rgba(0,0,0,.25);
}

.hero-tag {
    display: inline-block;
    background: #FFFFFF18;
    border: 1px solid #A5B4FC88;
    color: #DDE5FF;
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero h1 {
    color: white;
    font-size: clamp(28px, 4vw, 43px);
    font-weight: 800;
    margin: 15px 0 8px;
    letter-spacing: -1.5px;
}

.hero p {
    color: #D6E2FF;
    font-size: 15px;
    line-height: 1.8;
    max-width: 700px;
}

.section-title {
    font-size: 18px;
    font-weight: 700;
    color: #E0E7FF;
    margin: 22px 0 12px;
}

.panel {
    background: linear-gradient(135deg, #172541, #202449);
    border: 1px solid #354B76;
    border-radius: 18px;
    padding: 18px;
    margin: 12px 0;
}

.panel-title {
    font-weight: 700;
    color: white;
    font-size: 15px;
}

.muted {
    color: #A5B4D0;
    font-size: 13px;
    line-height: 1.7;
}

.status {
    display: inline-block;
    background: #123B35;
    color: #6EE7B7;
    border: 1px solid #237A63;
    padding: 5px 12px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
}

[data-testid="stChatMessage"] {
    background: #17243B;
    border: 1px solid #344768;
    border-radius: 18px;
    padding: 16px;
    margin: 12px 0;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #F1F5F9;
    line-height: 1.8;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(120deg, #192F54, #242B56);
    border-color: #5267B7;
}

[data-testid="stChatInput"] {
    background: #17243B;
    border: 1px solid #5369A5;
    border-radius: 18px;
}

[data-testid="stChatInput"] textarea {
    color: white !important;
}

.stButton > button {
    background: linear-gradient(110deg, #4263EB, #8053D9);
    color: white;
    border: 1px solid #6879E8;
    border-radius: 12px;
    font-weight: 700;
    padding: 10px 14px;
    transition: all .2s ease;
}

.stButton > button:hover {
    color: white;
    border-color: #C4B5FD;
    transform: translateY(-2px);
    box-shadow: 0 5px 20px #4338CA55;
}

.stSelectbox > div > div,
[data-testid="stFileUploader"] section {
    background: #17243B;
    border-color: #394D74;
    border-radius: 12px;
}

.stSelectbox label,
.stFileUploader label {
    color: #CBD5E1 !important;
    font-weight: 600;
}

[data-testid="stAudio"] {
    width: 100%;
}

hr {
    border-color: #293A5C;
}

footer, #MainMenu {
    visibility: hidden;
}

.footer {
    text-align: center;
    color: #71809D;
    font-size: 12px;
    padding: 25px 0 10px;
}

[data-testid="stAlert"] {
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- ASSISTANT ----------------

@st.cache_resource
def get_assistant():
    return RAGAssistant()


def speech_to_text(audio_bytes: bytes, language: str) -> str:
    import whisper

    if "whisper_model" not in st.session_state:
        model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny")
        with st.spinner("Loading voice recognition model..."):
            st.session_state.whisper_model = whisper.load_model(model_size)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
        audio_file.write(audio_bytes)
        audio_path = audio_file.name

    try:
        lang_code = "ur" if language == "Urdu" else "en"
        result = st.session_state.whisper_model.transcribe(
            audio_path, language=lang_code
        )
        return result.get("text", "").strip()
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


async def _make_speech(text: str, language: str) -> bytes:
    import edge_tts

    voice = (
        "ur-PK-AsadNeural"
        if language == "Urdu"
        else "en-US-AndrewMultilingualNeural"
    )

    audio = BytesIO()
    communicator = edge_tts.Communicate(text, voice)

    async for item in communicator.stream():
        if item.get("type") == "audio":
            audio.write(item["data"])

    return audio.getvalue()


def text_to_speech(text: str, language: str):
    try:
        return asyncio.run(_make_speech(text, language))
    except Exception as error:
        st.warning(f"Audio generation failed: {error}")
        return None


# ---------------- SESSION STATE ----------------

def init_state():
    defaults = {
        "collection": None,
        "messages": [],
        "pdf_name": None,
        "pdf_chunks": 0,
        "pending_question": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 0 20px;">
        <div style="font-size:34px;">🥝</div>
        <div style="font-size:22px;font-weight:800;color:white;">
            CHAT WITH <span style="color:#34D399;">KIWI 🥝</span>
        </div>
        <div style="font-size:11px;color:#94A3B8;">
            Your Intelligent AI Companion
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ⚙️ Preferences")

    language = st.selectbox(
        "Answer and voice language",
        ["English", "Urdu"],
    )

    st.markdown("### 📂 Your document")

    uploaded_pdf = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        help="Upload a text-based PDF.",
    )
    if uploaded_pdf and st.session_state.pdf_name != uploaded_pdf.name:
        try:
            if not uploaded_pdf.name.lower().endswith(".pdf"):
                raise ValueError("Only PDF files are allowed.")

            pdf_bytes = uploaded_pdf.getvalue()

            if not pdf_bytes.startswith(b"%PDF-"):
                raise ValueError("Invalid PDF file. Please upload a valid PDF.")

            assistant = get_assistant()

            with st.spinner("Processing your PDF and creating embeddings..."):
                collection, count = build_knowledge_base(
                    pdf_bytes,
                    assistant.embed_text,
                )

            st.session_state.collection = collection
            st.session_state.pdf_name = uploaded_pdf.name
            st.session_state.pdf_chunks = count
            st.session_state.messages = []
            st.success("Your document is ready!")

        except Exception as error:
            st.session_state.collection = None
            st.session_state.pdf_name = None
            st.error(f"PDF processing failed: {error}")

    if st.session_state.pdf_name:
        st.markdown(f"""
        <div class="panel">
            <div style="font-size:28px;">📄</div>
            <div class="panel-title">{st.session_state.pdf_name}</div>
            <p class="muted">Document processed successfully</p>
            <p class="muted">🧩 {st.session_state.pdf_chunks} text chunks</p>
            <span class="status">● READY</span>
        </div>
        """, unsafe_allow_html=True)

        if uploaded_pdf:
            st.download_button(
                "⬇️ Download current PDF",
                data=uploaded_pdf.getvalue(),
                file_name=uploaded_pdf.name,
                mime="application/pdf",
                use_container_width=True,
            )
    else:
        st.info("Upload a PDF to activate your assistant.")

    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### ✨ Assistant features")
    st.markdown("""
    - 📚 PDF understanding
    - 🧠 Gemini AI answers
    - 🔍 Document retrieval
    - 🎙️ Voice questions
    - 🔊 Spoken answers
    - 🌐 English and Urdu
    """)

    st.divider()
    st.caption("Powered by Gemini • ChromaDB • Whisper")


# ---------------- MAIN HEADER ----------------

st.markdown("""
<div class="hero">
    <span class="hero-tag">✦ YOUR PERSONAL AI COMPANION</span>
    <h1>Chat with Kiwi. 🚀</h1>
    <p>Turn your documents into conversations. Ask questions,
    understand complex concepts, and find information faster
    with your intelligent AI assistant.</p>
    <div style="margin-top:18px;color:#C7D2FE;font-size:12px;font-weight:700;">
        ✦ AI POWERED &nbsp;&nbsp; ✦ DOCUMENT GROUNDED
        &nbsp;&nbsp; ✦ VOICE ENABLED
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- DOCUMENT STATUS ----------------

if st.session_state.pdf_name:
    st.markdown(
        '<span class="status">● DOCUMENT ACTIVE</span>',
        unsafe_allow_html=True,
    )
    st.markdown(f"**Current PDF:** `{st.session_state.pdf_name}`")
else:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">👋 Welcome to your AI workspace!</div>
        <p class="muted">Upload a PDF from the sidebar to begin
        your conversation.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- WELCOME SUGGESTIONS ----------------

if not st.session_state.messages and st.session_state.pdf_name:

    st.markdown(
        '<div class="section-title">✨ What would you like to explore?</div>',
        unsafe_allow_html=True,
    )

    suggestions = [
        ("📖", "Summarize this PDF"),
        ("🎯", "What are the main topics?"),
        ("🧠", "Explain important concepts"),
    ]

    columns = st.columns(3)

    for index, (emoji, suggestion) in enumerate(suggestions):
        with columns[index]:
            if st.button(
                f"{emoji} {suggestion}",
                use_container_width=True,
            ):
                st.session_state.pending_question = suggestion
                st.rerun()


# ---------------- CHAT HISTORY ----------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])



# ---------------- COMPOSER DESIGN ----------------

st.markdown("""
<style>

/* Wider, more spacious application */
.block-container {
    max-width: 1500px !important;
    padding-top: 2rem !important;
    padding-bottom: 5rem !important;
}

/* Elegant message input */
[data-testid="stChatInput"] {
    border: 1px solid rgba(112, 145, 255, 0.45) !important;
    border-radius: 18px !important;
    background: rgba(24, 34, 57, 0.96) !important;
    box-shadow: 0 5px 22px rgba(30, 60, 150, 0.15) !important;
}

[data-testid="stChatInput"] textarea {
    color: #f4f6ff !important;
    font-size: 15px !important;
}

/* Compact microphone component */
iframe[title*="streamlit_mic_recorder"] {
    width: 76px !important;
    min-width: 76px !important;
    max-width: 76px !important;
    height: 66px !important;
    background: transparent !important;
    border: 1px solid rgba(112, 145, 255, 0.45) !important;
    border-radius: 17px !important;
    overflow: hidden !important;
}

/* Cleaner spacing */
[data-testid="stHorizontalBlock"] {
    align-items: end;
}

</style>
""", unsafe_allow_html=True)


# ---------------- PROFESSIONAL MESSAGE COMPOSER ----------------

import hashlib

st.session_state.setdefault("last_voice_audio_hash", None)

st.markdown("""
<style>
/* Message composer */
.composer-heading {
    color: #A5B4FC;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
    margin: 15px 0 9px 2px;
}

div[data-testid="stCustomComponentV1"] {
    width: 108px !important;
    min-width: 108px !important;
    max-width: 108px !important;
    flex: 0 0 108px !important;
    padding: 0 !important;
    overflow: hidden !important;
}

div[data-testid="stCustomComponentV1"] iframe {
    width: 108px !important;
    min-width: 108px !important;
    height: 76px !important;
    border: none !important;
    background: transparent !important;
}

div[data-testid="stTextInput"] input {
    min-height: 48px;
    border-radius: 14px;
    border: 1px solid rgba(130,150,255,0.4);
    background: #17233D;
    color: white;
}

div[data-testid="stFormSubmitButton"] button {
    min-height: 48px;
    border-radius: 14px;
    font-size: 20px;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="composer-heading">✦ ASK YOUR DOCUMENT</div>',
    unsafe_allow_html=True
)

audio = None
typed_question = None
submitted = False

input_col, microphone_col = st.columns(
    [0.86, 0.14],
    gap="small",
    vertical_alignment="bottom"
)

with input_col:
    with st.form("professional_message_form", clear_on_submit=True):
        message_col, send_col = st.columns(
            [0.86, 0.14],
            gap="small",
            vertical_alignment="bottom"
        )

        with message_col:
            typed_question = st.text_input(
                "Your message",
                placeholder="Ask anything about your PDF...",
                label_visibility="collapsed"
            )

        with send_col:
            submitted = st.form_submit_button(
                "➤",
                type="primary",
                use_container_width=True
            )

with microphone_col:
    audio = mic_recorder(
        start_prompt="🎙️ Record",
        stop_prompt="⏹️ Stop",
        just_once=True,
        format="wav",
        key="voice_recorder_fixed_v2"
    )

question = None
voice_question = False

# Typed message submission
if submitted and typed_question:
    question = typed_question.strip()

# Voice recording submission
if not question and audio and audio.get("bytes"):
    audio_bytes = audio["bytes"]
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()

    if audio_hash != st.session_state.last_voice_audio_hash:
        st.session_state.last_voice_audio_hash = audio_hash

        if st.session_state.collection is None:
            st.warning("📄 Please upload a PDF before asking a voice question.")
        else:
            try:
                with st.spinner("🎧 Listening to your question..."):
                    question = speech_to_text(audio_bytes, language)

                voice_question = bool(question)

                if question:
                    st.info(f"🎙️ Recognized: {question}")
                else:
                    st.warning("I couldn't recognize your speech. Please record again.")

            except Exception as error:
                st.error(f"Voice recognition failed: {error}")

# ---------------- GENERATE ANSWER ----------------

if question:
    if st.session_state.collection is None:
        st.warning("Please upload a PDF first.")
    else:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:
            with st.spinner("✨ Reading your PDF and preparing your answer..."):
                answer = get_assistant().answer_question(
                    st.session_state.collection,
                    question,
                    language
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            with st.chat_message("assistant"):
                st.markdown(answer)

            if voice_question:
                with st.spinner("🔊 Preparing spoken answer..."):
                    spoken = text_to_speech(answer, language)

                if spoken:
                    st.audio(spoken, format="audio/mp3")

        except Exception as error:
            st.error(f"Question answering failed: {error}")

# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div class="footer">
    <strong style="color:#A5B4FC;">CHAT WITH KIWI 🥝</strong><br>
    Built with Streamlit • Gemini • ChromaDB • Whisper • Edge TTS<br>
    Learn. Ask. Understand. 🚀
</div>
""", unsafe_allow_html=True)
