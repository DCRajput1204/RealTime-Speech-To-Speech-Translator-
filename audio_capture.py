import pyaudio
import numpy as np
import time
from utils import audio_queue, SILENCE_THRESHOLD, MAX_SILENCE_DURATION, calculate_rms , is_playing_audio
# Audio parameters
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000 # Sample rate

# Frame chunk size for recording
CHUNK = 1024

def audio_capture():
    audio = pyaudio.PyAudio()

    stream = audio.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK)

    print("Listening...")
    
    frames = []
    silent_chunks = 0
    recording_active = False

    while True:
        if is_playing_audio.is_set():
            if recording_active:
                print("System playing audio, ignoring mic input temporarily...")
            recording_active = False
            frames = []
            silent_chunks = 0
            time.sleep(0.1)
            continue
        
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_data = np.frombuffer(data, dtype=np.int16)

        
        rms = calculate_rms(audio_data)

        if rms > SILENCE_THRESHOLD:
            if not recording_active:
                print("Speech detected, starting recording...")
                recording_active = True
                frames = [] # Start new recording if speech detected after silence
            frames.append(audio_data)
            silent_chunks = 0
        else:
            if recording_active:
                frames.append(audio_data) # Keep recording silence briefly after speech
                silent_chunks += 1
                # If enough silent chunks, consider speech ended
                if silent_chunks > (RATE / CHUNK) * MAX_SILENCE_DURATION:
                    print("Silence detected, stopping recording...")
                    recording_active = False
                    if frames:
                        # Put the recorded audio into the queue for processing
                        full_audio_data = np.concatenate(frames)
                        audio_queue.put(full_audio_data)
                        frames = [] # Reset frames for next recording cycle
                    silent_chunks = 0 # Reset silent chunks
                    print("Listening...")
            else:
                # If not recording and silent, just clear frames to prevent accumulation
                frames = []
                silent_chunks = 0
        
        # This is a fallback to prevent infinite recording if no long silence is detected
        # and to process very long speech segments.
        if len(frames) > (RATE / CHUNK) * 10: # If recording for more than 10 seconds without long silence
            if recording_active: # Only process if we were actively recording speech
                print("Long speech detected, processing chunk...")
                full_audio_data = np.concatenate(frames)
                audio_queue.put(full_audio_data)
                frames = [] # Reset frames
                silent_chunks = 0
                recording_active = False # Temporarily stop recording state
                print("Listening...")


    stream.stop_stream()
    stream.close()
    audio.terminate()