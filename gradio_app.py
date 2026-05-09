import os
import time
import librosa
import numpy as np
import soundfile as sf
import torch
import gradio as gr
from transformers import (AutoModelForSpeechSeq2Seq, AutoProcessor, VitsModel, AutoTokenizer)

# --- Configuration for Audio Processing ---
SAMPLING_RATE_WHISPER = 16000 # Whisper's expected sampling rate
TEMP_AUDIO_DIR = "temp_audio_gradio" # Directory for temporary audio files

# Ensure the temporary directory exists
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

# --- Device Configuration ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    print(f"CUDA is available. GPU: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA is not available. Using CPU.")

# --- Helper function for RMS calculation ---
def calculate_rms(audio_data):
    if audio_data.size == 0:
        return 0
    sum_sq = np.sum(audio_data.astype(np.float64)**2)
    mean_sq = sum_sq / audio_data.size
    return np.sqrt(max(0, mean_sq))

# --- Silence Threshold for Gradio Input ---
GRADIO_SILENCE_THRESHOLD = 0.005 # Using the previously determined optimal value

# --- Load Models (Global scope so they are loaded only once) ---
# --- Speech-to-Text (Whisper) ---
print("Loading Whisper-medium model...")
processor_stt = AutoProcessor.from_pretrained("openai/whisper-medium")
model_stt = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-medium").to(device)
print("Whisper model loaded.")

# --- Text-to-Speech (MMS-TTS) ---
print("Loading MMS-TTS model...")
tokenizer_tts = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
model_tts = VitsModel.from_pretrained("facebook/mms-tts-eng").to(device)
print("MMS-TTS model loaded.")
OUTPUT_SAMPLING_RATE_TTS = model_tts.config.sampling_rate


# --- Core Processing Function for Gradio ---
def process_audio_for_app(mic_audio):
    if mic_audio is None:
        return "No audio input.", None

    input_sampling_rate, audio_data = mic_audio

    # Ensure audio_data is float32 and normalized if not already (Gradio usually does this)
    if isinstance(audio_data, list):
        audio_data = np.array(audio_data, dtype=np.float32)
    elif audio_data.dtype != np.float32:
        audio_data = audio_data.astype(np.float32)
    
    # Normalize if the audio seems to be outside the -1 to 1 range
    if np.max(np.abs(audio_data)) > 1.0:
        audio_data = audio_data / 32768.0

    # Resample if necessary (Whisper expects 16kHz)
    if input_sampling_rate != SAMPLING_RATE_WHISPER:
        audio_data = librosa.resample(y=audio_data, orig_sr=input_sampling_rate, target_sr=SAMPLING_RATE_WHISPER)

    # --- Silence Detection for Gradio Input ---
    rms_energy = calculate_rms(audio_data)
    print(f"RMS Energy of input audio: {rms_energy:.4f}")
    if rms_energy < GRADIO_SILENCE_THRESHOLD:
        return "No discernible speech detected (too quiet).", None

    # --- Whisper Inference ---
    inputs_stt = processor_stt(audio_data, sampling_rate=SAMPLING_RATE_WHISPER, return_tensors="pt")
    input_features_stt = inputs_stt.input_features.to(device)

    # --- DEBUGGING LINES ---
    print(f"Shape of input_features_stt: {input_features_stt.shape}")
    print(f"Type of input_features_stt: {input_features_stt.dtype}")
    print(f"Min/Max of input_features_stt: {input_features_stt.min().item()}/{input_features_stt.max().item()}")
    # -----------------------------

    with torch.no_grad():
        # --- Robustly get all necessary token IDs ---
        sot_token_id_val = None
        if hasattr(processor_stt.tokenizer, 'sot_token_id') and processor_stt.tokenizer.sot_token_id is not None:
            sot_token_id_val = processor_stt.tokenizer.sot_token_id
        elif "<|startoftranscript|>" in processor_stt.tokenizer.added_tokens_encoder:
            sot_token_id_val = processor_stt.tokenizer.added_tokens_encoder["<|startoftranscript|>"]
        elif processor_stt.tokenizer.convert_tokens_to_ids("<|startoftranscript|>") is not None:
             sot_token_id_val = processor_stt.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if sot_token_id_val is None:
            print("WARNING: Could not reliably find SOT token ID, using hardcoded value 2 for Whisper-medium.")
            sot_token_id_val = 2
        if sot_token_id_val is None:
             raise ValueError("Failed to obtain SOT token ID for Whisper model even with fallbacks.")

        transcribe_token_id_val = None
        if hasattr(processor_stt.tokenizer, 'get_command_token_id') and processor_stt.tokenizer.get_command_token_id("<|transcribe|>") is not None:
            transcribe_token_id_val = processor_stt.tokenizer.get_command_token_id("<|transcribe|>")
        elif "<|transcribe|>" in processor_stt.tokenizer.added_tokens_encoder:
            transcribe_token_id_val = processor_stt.tokenizer.added_tokens_encoder["<|transcribe|>"]
        elif processor_stt.tokenizer.convert_tokens_to_ids("<|transcribe|>") is not None:
             transcribe_token_id_val = processor_stt.tokenizer.convert_tokens_to_ids("<|transcribe|>")
        if transcribe_token_id_val is None:
            print("WARNING: Could not reliably find <|transcribe|> token ID, using hardcoded value 50359 for Whisper-medium.")
            transcribe_token_id_val = 50359
        if transcribe_token_id_val is None:
             raise ValueError("Failed to obtain <|transcribe|> token ID for Whisper model even with fallbacks.")

        translate_token_id_val = None
        if hasattr(processor_stt.tokenizer, 'get_command_token_id') and processor_stt.tokenizer.get_command_token_id("<|translate|>") is not None:
            translate_token_id_val = processor_stt.tokenizer.get_command_token_id("<|translate|>")
        elif "<|translate|>" in processor_stt.tokenizer.added_tokens_encoder:
            translate_token_id_val = processor_stt.tokenizer.added_tokens_encoder["<|translate|>"]
        elif processor_stt.tokenizer.convert_tokens_to_ids("<|translate|>") is not None:
             translate_token_id_val = processor_stt.tokenizer.convert_tokens_to_ids("<|translate|>")
        if translate_token_id_val is None:
            print("WARNING: Could not reliably find <|translate|> token ID, using hardcoded value 50358 for Whisper-medium.")
            translate_token_id_val = 50358
        if translate_token_id_val is None:
             raise ValueError("Failed to obtain <|translate|> token ID for Whisper model even with fallbacks.")

        en_lang_token_id_val = None
        if "<|en|>" in processor_stt.tokenizer.added_tokens_encoder:
            en_lang_token_id_val = processor_stt.tokenizer.added_tokens_encoder["<|en|>"]
        elif processor_stt.tokenizer.convert_tokens_to_ids("<|en|>") is not None:
             en_lang_token_id_val = processor_stt.tokenizer.convert_tokens_to_ids("<|en|>")
        if en_lang_token_id_val is None:
            print("WARNING: Could not reliably find <|en|> token ID, using hardcoded value 50259 for Whisper-medium.")
            en_lang_token_id_val = 50259
        if en_lang_token_id_val is None:
             raise ValueError("Failed to obtain <|en|> token ID for Whisper model even with fallbacks.")
             
        no_timestamps_token_id_val = None
        if hasattr(processor_stt.tokenizer, 'no_timestamps_token_id') and processor_stt.tokenizer.no_timestamps_token_id is not None:
            no_timestamps_token_id_val = processor_stt.tokenizer.no_timestamps_token_id
        elif "<|notimestamps|>" in processor_stt.tokenizer.added_tokens_encoder:
            no_timestamps_token_id_val = processor_stt.tokenizer.added_tokens_encoder["<|notimestamps|>"]
        elif processor_stt.tokenizer.convert_tokens_to_ids("<|notimestamps|>") is not None:
             no_timestamps_token_id_val = processor_stt.tokenizer.convert_tokens_to_ids("<|notimestamps|>")
        if no_timestamps_token_id_val is None:
            print("WARNING: Could not reliably find <|notimestamps|> token ID, using hardcoded value 50363 for Whisper-medium.")
            no_timestamps_token_id_val = 50363
        if no_timestamps_token_id_val is None:
             raise ValueError("Failed to obtain <|notimestamps|> token ID for Whisper model even with fallbacks.")


        # --- Step 1: Detect Language (using explicit decoder_input_ids) ---
        decoder_input_ids_lang_detect = torch.tensor([
            [sot_token_id_val, transcribe_token_id_val]
        ]).to(device)

        lang_detection_output = model_stt.generate(
            input_features_stt,
            decoder_input_ids=decoder_input_ids_lang_detect,
            max_new_tokens=1,
            do_sample=False,
        )
        
        # We don't return detected_language anymore, but keep its calculation for debugging/internal use
        detected_language = "Unknown"
        if lang_detection_output.shape[1] > 2:
            language_token_id = lang_detection_output[0, 2].item()
            decoded_lang_token = processor_stt.tokenizer.decode([language_token_id], skip_special_tokens=True)
            detected_language = decoded_lang_token.replace("<|", "").replace("|>", "").strip()
            if not detected_language:
                detected_language = "Unknown"
        # -----------------------------


        # --- Step 2: Generate the full English translation (using explicit decoder_input_ids) ---
        decoder_input_ids_translate = torch.tensor([
            [sot_token_id_val, en_lang_token_id_val, translate_token_id_val, no_timestamps_token_id_val]
        ]).to(device)
        
        predicted_ids_stt = model_stt.generate(
            input_features_stt,
            decoder_input_ids=decoder_input_ids_translate,
            max_new_tokens=256,
            do_sample=False,
        )
        transcription_english = processor_stt.batch_decode(predicted_ids_stt, skip_special_tokens=True)[0]

        # Print for debugging in the console
        print(f"Detected Language (for console only): {detected_language}") # Clarified print
        print(f"Translated Text (to English): {transcription_english}")

    # --- MMS-TTS Synthesis ---
    if not transcription_english.strip():
        return "No discernible speech or unable to translate.", None

    inputs_tts = tokenizer_tts(transcription_english, return_tensors="pt").to(device)

    with torch.no_grad():
        audio_array_tts = model_tts(**inputs_tts).waveform

    audio_array_output = audio_array_tts.cpu().numpy().squeeze()

    output_audio_path = os.path.join(TEMP_AUDIO_DIR, f"translated_speech_{time.time()}.wav")
    sf.write(output_audio_path, audio_array_output, OUTPUT_SAMPLING_RATE_TTS)

    return transcription_english, output_audio_path # Only two returns now


# --- Custom CSS for Styling ---
custom_css = """
/* Style for the main title */
/* We'll try a more specific selector to ensure it overrides Gradio's defaults */
.gradio-container h1 {
    color: #FFA500 !important; /* Orange color */
    font-size: 3.5em !important; /* Bigger size */
    font-weight: bold !important;
    text-align: center !important;
    text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2); /* Enhanced effect */
}

/* Style for the description paragraph */
/* Gradio description is often a <p> tag directly after the title, but also might be in a container */
.gradio-container p {
    font-size: 1.2em !important; /* Bigger size */
    text-align: center !important;
    max-width: 700px; /* Constrain width for multi-line centering */
    margin: 10px auto 20px auto !important; /* Center with auto margins and add vertical spacing */
    line-height: 1.5; /* Spacing between lines */
    padding: 0 20px; /* Some padding from left/right edges */
}

/* Ensure the specific description paragraph gets targeted if the above is too broad */
.gradio-description { /* This targets elements with the gradio-description class */
    font-size: 1.2em !important; /* Bigger size */
    text-align: center !important;
    max-width: 700px; /* Constrain width for multi-line centering */
    margin: 10px auto 20px auto !important; /* Center with auto margins and add vertical spacing */
    line-height: 1.5; /* Spacing between lines */
    padding: 0 20px; /* Some padding from left/right edges */
}


/* Remove resize handles for textboxes (adjust if specific IDs are needed) */
textarea.scrollable {
    resize: none !important; /* Disables resizing */
}

/* A more general selector for all textareas to ensure resize:none */
textarea {
    resize: none !important;
}
"""

# --- Gradio Interface Setup ---
iface = gr.Interface(
    fn=process_audio_for_app,
    inputs=gr.Audio(
        sources=["microphone"],
        type="numpy",
        label="Speak Here"
    ),
    outputs=[
        gr.Textbox(label="Translated Text (English)", lines=3, interactive=False), # Added lines=3 and interactive=False
        gr.Audio(label="Translated Audio", autoplay=True, type="filepath")
    ],
    title="Real-time Speech-to-Speech Translator",
    description="Unlock effortless multilingual communication! Use your microphone to speak naturally in any language. Our powerful AI system will then instantly detect the language you're speaking, provide a clear and accurate text translation into English, and seamlessly speak that translation back to you in real-time. Experience the future of speech-to-speech translation!",
    allow_flagging="never",
    css=custom_css # Added custom CSS here
)

if __name__ == "__main__":
    print("Launching Gradio app...")
    iface.launch(share=True)