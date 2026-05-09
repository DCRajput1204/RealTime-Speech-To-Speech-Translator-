# Real-Time Speech-to-Speech Translation (No API)

This project provides a real-time, offline speech-to-speech translation tool using local machine learning models without relying on external APIs. It includes an interactive web interface powered by **Gradio**.

## Features
- **Offline Processing:** No external API keys needed. All transcription and translation happen locally.
- **Gradio Interface:** Easy-to-use UI for recording audio and receiving the translated speech.
- **Multi-language Support:** Translates between supported languages using Hugging Face models.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/DCRajput1204/RealTime-Speech-To-Speech-Translator-.git
   cd RealTime-Speech-To-Speech-Translator-
   ```

2. **Create a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Note: Depending on your system, you may need to install `PyAudio` dependencies (like PortAudio on Mac/Linux).*

## Usage

To start the Gradio web interface, run:

```bash
python gradio_app.py
```

This will launch a local web server. Open the provided URL in your browser to interact with the application.

## Technologies Used
- **Gradio:** Web UI Framework
- **PyTorch & Transformers:** For local transcription, translation, and speech synthesis models
- **PyAudio & Soundfile:** Audio recording and processing
- **Librosa & Numpy:** Audio feature processing
