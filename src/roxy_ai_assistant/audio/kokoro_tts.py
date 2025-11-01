import threading
from typing import Optional, Callable

import numpy as np
import sounddevice as sd
from kokoro import KPipeline

# FRAME_SIZE = 1024  # smaller -> more responsive interruption (tweak if needed)


class KokoroTTSRealtime:
    def __init__(self, language_code: str = "a", sample_rate: int = 24000):
        self.pipeline = KPipeline(lang_code=language_code)
        self.sample_rate = sample_rate

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._thread_lock = threading.Lock()
        self._current_stream: Optional[sd.OutputStream] = None

    def __speak(
        self,
        text: str,
        voice: str = "af_heart",
        frame_size: int = 1024,
        on_speaking: Callable[[np.ndarray], None] = lambda x: None,
    ):
        """Background thread: consume generator and stream audio in small frames."""
        self._stop_event.clear()
        generator = self.pipeline(text, voice=voice)

        try:
            with sd.OutputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32"
            ) as stream:
                # Publish stream reference so stop() can abort it quickly
                with self._thread_lock:
                    self._current_stream = stream

                try:
                    for *_, audio in generator:
                        # Check stop before processing this yielded chunk
                        if self._stop_event.is_set():
                            try:
                                generator.close()
                            except Exception:
                                pass
                            return

                        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
                        n = arr.shape[0]
                        i = 0
                        # Stream in small frames so we can check stop_event frequently
                        while i < n:
                            if self._stop_event.is_set():
                                try:
                                    generator.close()
                                except Exception:
                                    pass
                                return
                            end = min(i + frame_size, n)
                            chunk = arr[i:end].reshape(-1, 1)
                            try:
                                on_speaking(
                                    chunk
                                )  # callback returning the current chunk
                                stream.write(chunk)
                            except Exception:
                                # If stop() aborted the stream, break out
                                if self._stop_event.is_set():
                                    return
                                raise
                            i = end
                except GeneratorExit:
                    pass
                except Exception as exc:
                    # Optional: log or re-raise depending on your needs
                    print("TTS stream error:", exc)
                finally:
                    on_speaking(np.array([]))  # signal end of speaking
        finally:
            with self._thread_lock:
                self._current_stream = None
            # Clear the event so subsequent speak() starts fresh
            self._stop_event.clear()
            print("Speech finished (or interrupted).")

    def speak(
        self,
        text: str,
        voice: str = "af_heart",
        on_speaking: Callable[[np.ndarray], None] = lambda x: None,
    ):
        """Start speaking; stops any previous speech first."""
        self.stop()  # ensure previous speech is stopped and thread joined
        self._thread = threading.Thread(
            target=self.__speak, args=(text, voice, 1024, on_speaking)
        )
        self._thread.start()

    def stop(self, timeout: float = 1.0):
        """Stop ongoing speech. Attempts to abort the stream for immediate stop."""
        self._stop_event.set()

        # Try to abort the stream immediately (if available)
        with self._thread_lock:
            stream = self._current_stream

        if stream is not None:
            try:
                # Some PortAudio bindings expose abort(); fall back to stop()
                if hasattr(stream, "abort"):
                    stream.abort()
                else:
                    stream.stop()
            except Exception:
                # ignore errors during abort/stop
                pass

        # Wait a bit for the thread to finish
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            # If still alive after join, we won't block indefinitely; the thread
            # should exit shortly because of the event and/or aborted stream.

        print("Stopped speaking.")

    def is_speaking(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def __del__(self):
        self.stop()


if __name__ == "__main__":
    tts = KokoroTTSRealtime()
    text = (
        "Hello there. This is real-time speech from Kokoro TTS. No file saving needed."
    )
    import time

    tts.speak(text)

    time.sleep(2)
    tts.stop()
    print("Stopped speaking.")
