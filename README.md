# RAG PDF Voice Chatbot — Equal Three-Person Distribution

## Team ownership (equal 1/3 project contribution each)

| Member | Owned file | Responsibility |
|---|---|---|
| Zia ul Islam | `zia_pdf_processing.py` | PDF extraction, text cleaning/chunking, page metadata, ChromaDB knowledge-base construction |
| Hazza | `hazza_rag.py` | Gemini configuration, document/query embeddings, vector retrieval, context building, prompt engineering, answer generation |
| Irshad | `irshad_app.py` | Streamlit UI, upload flow, session state, chat history, Whisper voice input, Edge TTS voice output, integration |

The files are separate, but they are integrated into one working application. Each member's file has a small direct-run self-test where appropriate. The full application is launched with Streamlit.

## Run on macOS (Apple Silicon or Intel)

Python 3.11 is recommended. Whisper may require FFmpeg.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
brew install ffmpeg
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and replace `PASTE_YOUR_API_KEY_HERE` with your own Google AI Studio API key. Do not share `.env` or publish your key.

Run the complete application:

```bash
streamlit run irshad_app.py
```

Open `http://localhost:8501` if Streamlit does not open it automatically.

## Run each member's module check

```bash
python zia_pdf_processing.py
python hazza_rag.py
```

Irshad's file is the Streamlit application entry point:

```bash
streamlit run irshad_app.py
```

## Demo

1. Choose English or Urdu in the sidebar.
2. Upload a text-based PDF.
3. Wait for PDF extraction, chunking, embeddings, and ChromaDB indexing.
4. Ask a question in the chat box.
5. Record a voice question and stop recording.
6. Review the recognized question and play the spoken answer.

## Notes and limitations

- A Google AI Studio API key and internet access are required for Gemini embeddings and answers.
- This version extracts selectable PDF text. Scanned/image-only PDFs require OCR and are not supported here.
- Whisper downloads its model the first time voice transcription is used; FFmpeg is required by Whisper.
- Browser microphone permission is required for voice input.
- Edge TTS requires internet access.
- ChromaDB uses an in-memory client in this simple project. Upload and process the PDF again after restarting the app.
- Never commit your `.env` file or API key to GitHub.
