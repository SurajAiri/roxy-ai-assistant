import threading

import numpy as np
import sounddevice as sd
from kokoro import KPipeline


class InterruptibleKokoroTTS:
    def __init__(self, language_code: str = "a"):
        self.pipeline = KPipeline(lang_code=language_code)
        self.sample_rate = 24000
        self.is_speaking = False
        self.should_stop = False
        self.current_stream = None
        self.speak_thread = None
        self.lock = threading.Lock()

    def _speak_worker(self, text: str, voice: str = "af_heart"):
        """Worker method that runs in separate thread"""
        import time

        start = time.time()
        try:
            generator = self.pipeline(text, voice=voice)

            with sd.OutputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32"
            ) as stream:
                with self.lock:
                    self.current_stream = stream
                    self.is_speaking = True

                for i, (gs, ps, audio) in enumerate(generator):
                    # Check if we should stop
                    if self.should_stop:
                        break  # Silent interrupt

                    chunk = np.array(audio, dtype="float32").reshape(-1, 1)

                    try:
                        stream.write(chunk)
                        # Optional: only print progress without phoneme details
                        # print(f"Playing chunk {i}...")
                    except Exception as e:
                        print(f"Audio output error: {e}")
                        break

        except Exception as e:
            print(f"TTS Error: {e}")
        finally:
            with self.lock:
                self.is_speaking = False
                self.current_stream = None
                self.should_stop = False
            end = time.time()
            print(f"Speech finished in {end - start:.2f} seconds.")

    def speak(self, text: str, voice: str = "af_heart", blocking: bool = False):
        """
        Start speaking text. Can be interrupted.

        Args:
            text: Text to speak
            voice: Voice to use
            blocking: If True, wait for speech to complete
        """
        # Stop any current speech first
        self.stop()

        # Reset stop flag
        self.should_stop = False

        # Start new speech in thread
        self.speak_thread = threading.Thread(
            target=self._speak_worker, args=(text, voice), daemon=True
        )
        self.speak_thread.start()

        if blocking:
            self.speak_thread.join()

    def stop(self):
        """Stop current speech immediately"""
        with self.lock:
            if self.is_speaking:
                self.should_stop = True
                # Removed print statement for silent operation

        # Wait for thread to finish
        if self.speak_thread and self.speak_thread.is_alive():
            self.speak_thread.join(timeout=1.0)

    def is_currently_speaking(self) -> bool:
        """Check if TTS is currently speaking"""
        with self.lock:
            return self.is_speaking

    def wait_until_done(self):
        """Wait until current speech is complete"""
        if self.speak_thread and self.speak_thread.is_alive():
            self.speak_thread.join()


if __name__ == "__main__":
    tts = InterruptibleKokoroTTS()
    tts.speak(
        "Hello, this is a test of the interruptible TTS system.", voice="af_heart"
    )
    # Simulate user interrupt after 2 seconds
    import time

    time.sleep(2)
    tts.stop()
    print("Speech interrupted by user.")
