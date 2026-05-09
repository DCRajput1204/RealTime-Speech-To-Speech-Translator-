# >>> YOUR main.py SHOULD BE COMPLETELY REPLACED WITH THIS <<<
import threading
import time
from audio_capture import audio_capture
from translate_and_synthesize import translate_and_synthesize
from utils import audio_queue, is_playing_audio # Import the new is_playing_audio event

def main():
    # Start the audio capture thread
    audio_capture_thread = threading.Thread(target=audio_capture, daemon=True)
    audio_capture_thread.start()

    # Start the translation and synthesis thread
    translation_thread = threading.Thread(target=translate_and_synthesize, daemon=True)
    translation_thread.start()

    print("\n--- Speech-to-Speech Translation System ---")
    print("Type 'Y' to listen for a phrase, 'N' to exit.")

    while True:
        choice = input("Ready to listen? (Y/N): ").strip().lower()

        if choice == 'y':
            print("Press Enter to signal the system to start listening for a new phrase.")
            print("It will process once it detects silence after your speech.")
            input("Press Enter to begin speaking...") # Waits for user to press enter

            # Clear any lingering audio in the queue before starting new capture
            while not audio_queue.empty():
                try:
                    audio_queue.get_nowait()
                except:
                    pass
            
            print("Listening for your speech...")
            
            # Wait until the system finishes speaking (if it generated output)
            while is_playing_audio.is_set():
                time.sleep(0.1) # Wait for playback to finish
            
            print("Translation processed (or no speech detected).")
            
        elif choice == 'n':
            print("Exiting system. Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 'Y' or 'N'.")
        
        print("\n--- Next Round ---")

if __name__ == "__main__":
    main()