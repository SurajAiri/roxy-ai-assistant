import numpy as np
import sounddevice as sd
from kokoro import KPipeline


class KokoroTTSRealtime:
    def __init__(self, language_code: str = "a"):
        self.pipeline = KPipeline(lang_code=language_code)
        self.sample_rate = 24000  # Kokoro default

    def speak(self, text: str, voice: str = "af_heart"):
        """
        Stream generated audio directly to speakers in real-time.
        """
        import time

        start = time.time()
        generator = self.pipeline(text, voice=voice)

        # Open an output stream
        with sd.OutputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32"
        ) as stream:
            for i, (gs, ps, audio) in enumerate(generator):
                # Kokoro yields NumPy arrays, usually float32 already
                # but ensure correct dtype and shape
                chunk = np.array(audio, dtype="float32").reshape(-1, 1)

                # Write chunk to audio device
                stream.write(chunk)

                # (Optional) print progress info
                print(f"Played chunk {i}, phoneme: {ps}, grapheme: {gs}")
        end = time.time()
        print(f"Speech finished in {end - start:.2f} seconds.")

    def stop(self):
        sd.stop()


if __name__ == "__main__":
    tts = KokoroTTSRealtime()
    text = (
        "Hello there. This is real-time speech from Kokoro TTS. No file saving needed."
    )
    import time

    # start = time.time()
    tts.speak(text)
    # end = time.time()
    # print(f"Speech finished in {end - start:.2f} seconds.")
