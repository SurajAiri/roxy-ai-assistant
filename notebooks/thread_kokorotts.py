# import numpy as np
# import sounddevice as sd
# from kokoro import KPipeline


# class KokoroTTSRealtime:
#     def __init__(self, language_code: str = "a"):
#         self.pipeline = KPipeline(lang_code=language_code)
#         self.sample_rate = 24000  # Kokoro default
#         self.speaking_stream = sd.OutputStream(
#             samplerate=self.sample_rate, channels=1, dtype="float32"
#         )
#         self.can_speak = True

#     def __speak(self, text: str, voice: str = "af_heart"):
#         """
#         Stream generated audio directly to speakers in real-time.
#         """
#         self.can_speak = True
#         generator = self.pipeline(text, voice=voice)

#         # Open an output stream
#         self.speaking_stream.start()
#         for i, (gs, ps, audio) in enumerate(generator):
#             # Check if we should stop speaking
#             if not self.can_speak:
#                 break
#             print(self.can_speak)

#             # Kokoro yields NumPy arrays, usually float32 already
#             # but ensure correct dtype and shape
#             chunk = np.array(audio, dtype="float32").reshape(-1, 1)

#             # Write chunk to audio device
#             self.speaking_stream.write(chunk)

#         print("Speech finished.")
#         self.can_speak = False

#     def speak(self, text: str, voice: str = "af_heart"):
#         import threading

#         if self.can_speak:
#             self.stop()
#         self.speaking_thread = threading.Thread(target=self.__speak, args=(text, voice))
#         self.speaking_thread.start()

#     def stop(self):
#         self.can_speak = False
#         self.speaking_stream.stop()
#         print("Stopped speaking.", self.can_speak)

#     def __del__(self):
#         self.speaking_stream.close()
#         self.stop()
#         print("Cleaned up.")


# if __name__ == "__main__":
#     tts = KokoroTTSRealtime()
#     text = (
#         "Hello there. This is real-time speech from Kokoro TTS. No file saving needed."
#     )
#     import time

#     # start = time.time()
#     tts.speak(text)
#     # end = time.time()
#     # print(f"Speech finished in {end - start:.2f} seconds.")
#     time.sleep(2)
#     tts.stop()
#     print("Stopped speaking.")


import threading
from typing import Optional

import numpy as np
import sounddevice as sd
from kokoro import KPipeline


class KokoroTTSRealtime:
    def __init__(self, language_code: str = "a", sample_rate: int = 24000):
        self.pipeline = KPipeline(lang_code=language_code)
        self.sample_rate = sample_rate

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._thread_lock = threading.Lock()
        self._current_stream: Optional[sd.OutputStream] = None

    def __speak(self, text: str, voice: str = "af_heart"):
        """Background thread: consume generator and stream audio in small frames."""
        self._stop_event.clear()
        generator = self.pipeline(text, voice=voice)

        FRAME_SIZE = 1024  # smaller -> more responsive interruption (tweak if needed)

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
                            end = min(i + FRAME_SIZE, n)
                            chunk = arr[i:end].reshape(-1, 1)
                            try:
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
            with self._thread_lock:
                self._current_stream = None
            # Clear the event so subsequent speak() starts fresh
            self._stop_event.clear()
            print("Speech finished (or interrupted).")

    def speak(self, text: str, voice: str = "af_heart"):
        """Start speaking; stops any previous speech first."""
        self.stop()  # ensure previous speech is stopped and thread joined
        self._thread = threading.Thread(target=self.__speak, args=(text, voice))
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

    # time.sleep(2)
    # tts.stop()
    # print("Stopped speaking.")
