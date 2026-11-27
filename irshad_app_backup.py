"""Irshad — Modern AI PDF Chat Interface."""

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
    page_title="DevNexus PDF AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- CUSTOM DESIGN --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #080E1D 0%, #101A33 55%, #11152B 100%);
    color: #F1F5F9;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111B32, #0B1224);
    border-right: 1px solid #263657;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.hero {
    background: linear-gradient(115deg, #172B52, #39256D 65%, #173C69);
    border: 1px solid #40548B;
    border-radius: 24px;
    padding: 30px 32px;
    margin: 8px 0 25px 0;
    box-shadow: 0 12px 40px rgba(0,0,0,.25);
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
    margin: 0;
    letter-spacing: -1px;
}

.hero p {
    color: #C7D2FE;
    font-size: 15px;
    margin: 10px 0 0 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(129,140,248,.20);
    border: 1px solid #818CF8;
    border-radius: 30px;
    padding: 6px 13px;
    color: #C7D2FE;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 14px;
}

.section-heading {
    color: #E0E7FF;
    font-size: 17px;
    font-weight: 700;
    margin: 18px 0 10px 0;
}

.info-card {
    background: linear-gradient(120deg, #172844, #20234B);
    border: 1px solid #344A78;
    border-radius: 17px;
    padding: 17px;
    margin: 12px 0;
}

.info-card p {
    color: #A5B4FC;
    font-size: 13px;
    margin: 5px 0;
}

.info-card strong {
    color: #FFFFFF;
}

.status-pill {
    display: inline-block;
    background: #123B35;
    color: #6EE7B7;
    border: 1px solid #237A63;
    padding: 5px 12px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
}

[data-testid="stChatMessage"] {
    background: #17243B;
    border: 1px solid #2C4164;
    border-radius: 18px;
    padding: 16px;
    margin: 12px 0;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(110deg, #182F54, #202A55);
    border-color: #5267B7;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #F1F5F9;
    line-height: 1.75;
}

[data-testid="stChatInput"] {
    border: 1px solid #5267A2;
    border-radius: 18px;
    background: #17243B;
}

[data-testid="stChatInput"] textarea {
    color: white !important;
}

.stButton > button {
    background: linear-gradient(110deg, #4263EB, #8053D9);
    color: white;
    border: 0;
    border-radius: 12px;
    font-weight: 700;
    padding: 10px 15px;
    transition: .2s;
}

.stButton > button:hover {
    border: 1px solid #A5B4FC;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 5px 20px #4338CA55;
}

.stSelectbox > div > div,
.stFileUploader section {
    background: #17243B;
    border-color: #394D74;
    border-radius: 12px;
}

.stFileUploader label, .stSelectbox label {
    color: #CBD5E1 !important;
    font-weight: 600;
}

hr {
    border-color: #293A5C;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

.bottom-note {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 25px 0 10px 0;
}
</style>
""", unsafe_allow_html=True)


# -------------------- ASSISTANT --------------------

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


# -------------------- SESSION STATE --------------------

def init_state():
    defaults = {
        "collection": None,
        "messages": [],
        "pdf_name": None,
        "pdf_chunks": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# -------------------- SIDEBAR --------------------

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 0 22px 0;">
        <div style="font-size:30px;">🤖</div>
        <div style="font-size:21px;font-weight:800;color:white;">
            PDF AI <span style="color:#818CF8;">ASSISTANT</span>
        </div>
        <div style="font-size:11px;color:#94A3B8;">
            Intelligent Document Conversation
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚙️ Preferences")

    language = st.selectbox(
        "Response language",
        ["English", "Urdu"],
    )

    st.markdown("### 📂 Your document")

    uploaded_pdf = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        help="Upload a text-based PDF to start chatting.",
    )

    if uploaded_pdf and st.session_state.pdf_name != uploaded_pdf.name:
        try:
            assistant = get_assistant()

            with st.spinner("Processing your document..."):
                collection, count = build_knowledge_base(
                    uploaded_pdf.getvalue(),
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
        <div class="info-card">
            <div style="font-size:25px;">📄</div>
            <strong>{st.session_state.pdf_name}</strong>
            <p>Document successfully processed</p>
            <p>🧩 {st.session_state.pdf_chunks} text chunks</p>
            <span class="status-pill">● READY</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Upload a PDF to activate your AI assistant.")

    st.markdown("---")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### ✨ Features")
    st.markdown("""
    - 📚 PDF document analysis
    - 🧠 Gemini AI answers
    - 🔍 Context-based retrieval
    - 🎙️ Voice questions
    - 🔊 Spoken responses
    - 🌐 English and Urdu
    """)

    st.markdown("---")
    st.caption("Powered by Gemini • ChromaDB • Whisper")


# -------------------- MAIN HEADER --------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ YOUR PERSONAL DOCUMENT AI</div>
    <h1>Chat with Your PDF. 🚀</h1>
    <p>Upload your documents, ask questions, and discover information
    through an intelligent AI conversation.</p>
    <div style="margin-top:19px;">
        <span style="color:#A5F3FC;font-size:12px;">
        ● AI POWERED &nbsp;&nbsp; ● DOCUMENT GROUNDED
        &nbsp;&nbsp; ● VOICE ENABLED
        </span>
    </div>
</div>
""", unsafe_allow_html=True)


# -------------------- DOCUMENT STATUS --------------------

if st.session_state.pdf_name:
    st.markdown(
        f'<div class="status-pill">● DOCUMENT ACTIVE</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"**Current document:** `{st.session_state.pdf_name}`"
    )
else:
    st.markdown("""
    <div class="info-card">
        <strong>👋 Welcome to your AI workspace!</strong>
        <p>Upload a PDF from the left sidebar and ask your first question.</p>
    </div>
    """, unsafe_allow_html=True)


# -------------------- WELCOME SCREEN --------------------

if not st.session_state.messages and st.session_state.pdf_name:

    st.markdown('<div class="section-heading">✨ Start a conversation</div>',
                unsafe_allow_html=True)

    suggestions = [
        "📖 Summarize this PDF",
        "🎯 What are the main topics?",
        "🧠 Explain the important concepts",
    ]

    cols = st.columns(3)

    for index, suggestion in enumerate(suggestions):
        with cols[index]:
            if st.button(suggestion, use_container_width=True):
                st.session_state.pending_question = suggestion.split(" ", 1)[1]
                st.rerun()


# -------------------- CHAT HISTORY --------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# -------------------- VOICE INPUT --------------------

st.markdown('<div class="section-heading">🎙️ Voice assistant</div>',
            unsafe_allow_html=True)

voice_col, help_col = st.columns([1, 2])

with voice_col:
    audio = mic_recorder(
        start_prompt="🎙️ Start recording",
        stop_prompt="⏹️ Stop recording",
        just_once=True,
        format="wav",
        key="voice_recorder",
    )

with help_col:
    st.caption(
        "You can speak your question instead of typing. "
        "Your voice will be converted into text."
    )


# -------------------- QUESTION INPUT --------------------

typed_question = st.chat_input(
    "💬 Ask anything about your PDF..."
)

question = typed_question or st.session_state.pop("pending_question", None)
voice_question = False

if not question and audio and st.session_state.collection is not None:
    try:
        with st.spinner("🎧 Understanding your voice..."):
            question = speech_to_text(audio["bytes"], language)

        voice_question = True

        if question:
            st.info(f"Recognized question: {question}")

    except Exception as error:
        st.error(f"Voice recognition error: {error}")


# -------------------- ANSWER GENERATION --------------------

if question:

    if st.session_state.collection is None:
        st.warning("Please upload a PDF first.")

    else:
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:
            with st.spinner("✨ Reading your PDF and preparing an answer..."):
                answer = get_assistant().answer_question(
                    st.session_state.collection,
                    question,
                    language,
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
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


# -------------------- FOOTER --------------------

st.markdown("---")

st.markdown("""
<div class="bottom-note">
    <strong style="color:#A5B4FC;">PDF AI ASSISTANT</strong><br>
    Built with Streamlit • Gemini • ChromaDB • Whisper • Edge TTS<br>
    <span style="color:#475569;">Learn. Ask. Understand. 🚀</span>
</div>
""", unsafe_allow_html=True)
