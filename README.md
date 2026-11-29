# RAG PDF Voice Chatbot — Software Quality Engineering Assignment 3

## 1. Project Overview

This project is a Retrieval-Augmented Generation (RAG) PDF chatbot. Users can upload a PDF document and ask questions about its content. The application supports English and Urdu responses, voice input and text-to-speech output.

## 2. Team Responsibilities

| Member | Main File | Responsibility |
|---|---|---|
| Zia ul Islam | `zia_pdf_processing.py` | PDF extraction, text cleaning, chunking and ChromaDB storage |
| Hazza | `hazza_rag.py` | Embeddings, document retrieval, context building and Gemini response generation |
| Irshad | `irshad_app.py` | Streamlit interface, PDF upload, chat history and voice integration |

## 3. Technologies Used

- Python
- Streamlit
- PyMuPDF
- ChromaDB
- Google Gemini API
- Selenium
- Postman
- Apache JMeter
- FastAPI
- Node.js

## 4. Installation

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install Node.js dependencies:

```bash
npm install
```

Configure your Google API key using the project's environment configuration. Never upload API keys or `.env` files to GitHub.

## 5. Run the Application

Start the Streamlit application:

```bash
python -m streamlit run irshad_app.py
```

Open:

`http://localhost:8501`

## 6. Python Unit Testing

Run the assignment tests:

```bash
python -m unittest -v test_assignment3
```

The recorded test execution contained 24 passing tests.

## 7. Selenium Testing

Run the browser automation tests:

```bash
node selenium_assignment3.js
```

The recorded execution contained 8 passing Selenium tests.

Screenshots and execution results are included in the repository.

## 8. Postman API Testing

Start the FastAPI application:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

Import `RAG_AI_Chatbot_Postman_Collection_Complete.json` into Postman and execute the requests.

The recorded collection execution contained 4 passing requests.

**Note:** The `/ask` endpoint currently validates and acknowledges questions using a demonstration response. It does not generate a real Gemini answer.

## 9. Apache JMeter Testing

The repository includes:

- `RAG_Chatbot_5_Users.jmx`
- `RAG_Chatbot_20_Users.jmx`
- JMeter CSV and JTL result files.

These tests target the FastAPI health endpoint:

`http://127.0.0.1:8000/health`

They measure API health-endpoint performance, not the complete RAG chatbot pipeline.

## 10. Known Limitations

- Scanned/image-only PDFs require OCR, which is not implemented.
- Gemini requires a valid API key and internet access.
- ChromaDB uses in-memory storage in this version.
- Voice input requires microphone permission and the required audio dependencies.

## 11. Repository Structure

Important testing files:

- `test_assignment3.py`
- `assignment3_test_results.txt`
- `selenium_assignment3.js`
- `selenium_results.json`
- `RAG_AI_Chatbot_Postman_Collection_Complete.json`
- `RAG_Chatbot_5_Users.jmx`
- `RAG_Chatbot_20_Users.jmx`
- `jmeter_results_5_users.csv`
- `jmeter_results_20_users.csv`

## 12. GitHub Workflow

Assignment testing work is maintained in the feature branch:

`sqe-assignment-3-testing`

Changes are submitted for review through a Pull Request before merging into `main`.
