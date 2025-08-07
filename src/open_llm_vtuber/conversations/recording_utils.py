import os
import numpy as np
from scipy.io.wavfile import write
from datetime import datetime

RECORDINGS_DIR = "recordings"
os.makedirs(RECORDINGS_DIR, exist_ok=True)


def save_recording(audio_data: np.ndarray, text: str, sample_rate: int = 16000):
    """
    Saves the audio and text of a conversation.

    Args:
        audio_data (np.ndarray): The audio data to save.
        text (str): The transcribed text to save.
        sample_rate (int): The sample rate of the audio.
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base_filename = os.path.join(RECORDINGS_DIR, f"recording_{timestamp}")

        # Save audio as WAV
        wav_filename = f"{base_filename}.wav"
        write(wav_filename, sample_rate, audio_data.astype(np.int16))

        # Save text as TXT
        txt_filename = f"{base_filename}.txt"
        with open(txt_filename, "w", encoding="utf-8") as f:
            f.write(text)

    except Exception as e:
        # Log the error, but don't crash the conversation
        print(f"Error saving recording: {e}")
