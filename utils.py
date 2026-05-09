import pygame
import threading
import queue
import numpy as np
import librosa
import os 

pygame.mixer.init()

# Audio queue for communication between capture and processing threads
audio_queue = queue.Queue()
is_playing_audio = threading.Event()

# Threshold for silence detection (adjust as needed)
SILENCE_THRESHOLD = 1000  # Default value for 16-bit audio. Adjust if too sensitive/insensitive.
MAX_SILENCE_DURATION = 2  # Seconds of silence to consider speech ended (Adjusted to 2s)

# --- Audio Capture Thread (from your original setup) ---
# This part assumes your audio_capture setup from main.py will use this queue.
# No changes needed here, just including for completeness if it was part of utils.py originally.
# If audio_capture is in main.py, ensure it properly puts data into audio_queue.

# --- Helper function for RMS calculation ---
def calculate_rms(audio_data):
    # Ensure audio_data is a numpy array for RMS calculation
    if isinstance(audio_data, list):
        audio_data = np.array(audio_data)
    if audio_data.size == 0:
        return 0
    
    # Calculate the sum of squares. Use float64 to maintain precision.
    sum_sq = np.sum(audio_data.astype(np.float64)**2)
    
    # Ensure the value passed to sqrt is non-negative
    mean_sq = sum_sq / audio_data.size
    
    # Take the square root of the mean square, clamping to zero if slightly negative
    return np.sqrt(max(0, mean_sq))


# --- MODIFIED PLAY_AUDIO FUNCTION ---
def play_audio(file_path):
    try:
        is_playing_audio.set() # <<< Add this
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
    except pygame.error as e:
        print(f"Pygame audio error: {e}")
    finally:
        try:
            pygame.mixer.music.unload()
        except pygame.error:
            pass 
        
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except OSError as e:
            print(f"Error removing audio file {file_path}: {e}")
        
        is_playing_audio.clear() # <<< Add this 
# --- END MODIFIED PLAY_AUDIO FUNCTION ---