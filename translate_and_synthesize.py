import os
import time
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import (AutoModelForSpeechSeq2Seq, AutoProcessor, VitsModel, AutoTokenizer)
from utils import audio_queue, calculate_rms, play_audio # play_audio is now modified in utils.py

import pygame
pygame.init()
pygame.mixer.init()

# --- Device Configuration ---
# This will automatically use your 3050 Ti if CUDA is properly installed and detected by PyTorch.
# Otherwise, it will fall back to CPU.
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    print(f"CUDA is available. GPU: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA is not available. Using CPU.")


print("Loading Whisper-tiny model...")
processor_stt = AutoProcessor.from_pretrained("openai/whisper-small")
model_stt = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-small").to(device)
print("Whisper model loaded.")


print("Loading MMS-TTS model...")
tokenizer_tts = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
model_tts = VitsModel.from_pretrained("facebook/mms-tts-eng").to(device)
print("MMS-TTS model loaded.")


def translate_and_synthesize():
    print("Translation and Synthesis thread started. Waiting for audio...")
    while True:
        audio_data = audio_queue.get()
        if audio_data.size == 0:
            # This can happen if silence threshold is met but no actual speech was captured
            continue

        rms_energy = calculate_rms(audio_data)
        # Only process if there's significant audio (not just background noise)
        if rms_energy < 10: # Adjust this threshold if real speech is being ignored
            continue

        audio_file_path = 'audio_chunk.wav'
        try:
            sf.write(audio_file_path, audio_data, 16000)
        except Exception as e:
            print(f"Error writing audio_chunk.wav: {e}")
            continue

        try:
            waveform, sampling_rate = librosa.load(audio_file_path, sr=16000)
            # Delete the audio chunk file as soon as it's loaded to prevent locks
            os.remove(audio_file_path) 
        except Exception as e:
            print(f"Error loading or deleting audio_chunk.wav: {e}")
            continue

        # Prepare input for Whisper
        inputs_stt = processor_stt(waveform, sampling_rate=sampling_rate, return_tensors="pt")
        input_features_stt = inputs_stt.input_features.to(device)

        with torch.no_grad():
            # Generate translation using Whisper
            forced_decoder_ids = processor_stt.get_decoder_prompt_ids(language="en", task="translate")
            predicted_ids_stt = model_stt.generate(input_features_stt, forced_decoder_ids=forced_decoder_ids)
            transcription_english = processor_stt.batch_decode(predicted_ids_stt, skip_special_tokens=True)[0]
            print(f"Translated Text (to English): {transcription_english}")

        # --- MMS-TTS Synthesis ---
        # Prepare text input for MMS-TTS
        inputs_tts = tokenizer_tts(transcription_english, return_tensors="pt").to(device)

        with torch.no_grad():
            # Generate audio waveform
            audio_array_tts = model_tts(**inputs_tts).waveform
        
        # Extract audio array from tensor and move to CPU if it was on GPU
        audio_array = audio_array_tts.cpu().numpy().squeeze()
        
        # Get the sampling rate from the MMS-TTS model's configuration
        output_sampling_rate = model_tts.config.sampling_rate
        
        speech_file_path = "speech_output.wav"
        try:
            sf.write(speech_file_path, audio_array, output_sampling_rate)
        except Exception as e:
            print(f"Error writing speech_output.wav: {e}")
            continue

        # Play the generated speech. The play_audio function (from utils.py)
        # is now responsible for unloading and deleting the file after playback.
        play_audio(speech_file_path)