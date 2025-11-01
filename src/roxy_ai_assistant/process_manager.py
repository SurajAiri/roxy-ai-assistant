import asyncio
import queue
import threading

import numpy as np
import sounddevice as sd
import torch

from roxy_ai_assistant.audio.aec import AEC
from roxy_ai_assistant.audio.kokoro_tts import KokoroTTSRealtime
from roxy_ai_assistant.audio.transcriber import FasterWhisperTranscriber
from roxy_ai_assistant.audio.vad import SileroVADModel
from roxy_ai_assistant.llm.agent import LLMAgent


class ProcessManager:
    def __init__(self, mcp_server: dict = {}):
        self.is_running = False
        self.is_recording = False
        self.initialized = False

        # Initialize audio components
        self.stream = None
        self.audio_thread = None
        self.audio_queue = queue.Queue()
        self.transcriber = FasterWhisperTranscriber()
        self.vad = SileroVADModel()
        self._tts = KokoroTTSRealtime()
        self.aec = AEC()
        self.llm = LLMAgent(mcp_server)

        self.tts_buffer = np.array([])
        self.mic_buffer = np.array([])
        self.audio_buffer = np.array([])

    def _on_tts_speaking(self, data: np.ndarray):
        self.tts_buffer = data.copy()

    def _audio_instream_callback(self, indata, frames, time, status):
        print(f"Recording status: {status}") if status else None
        try:
            if self.tts_buffer.size == indata.size:
                processed = self.aec.cancel_echo(indata, self.tts_buffer)
                self.audio_queue.put(np.array(processed, dtype=np.float32))
            else:
                self.audio_queue.put(indata.copy())
        except Exception as e:
            print(f"Error in audio callback: {e}")

    def is_speaking(self):
        return self.tts_buffer.size > 0

    def speak(self, text: str):
        self._tts.speak(text, on_speaking=self._on_tts_speaking)

    async def init(self):
        if self.initialized:
            print("ProcessManager is already initialized.")
            return
        try:
            await self.llm.initialize()
            self.initialized = True
            print("ProcessManager initialized successfully.")
        except Exception as e:
            print(f"Error initializing ProcessManager: {e}")
            self.initialized = False

    def start(self):
        if not self.initialized:
            print("Error: ProcessManager not initialized properly.")
            print("call init() before start()")
            return
        if self.is_running:
            print("ProcessManager is already running.")
            return

        self.is_running = True
        self.stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            callback=self._audio_instream_callback,
            device=None,
            blocksize=512,
        )
        self.stream.start()
        if self.audio_thread is None or not self.audio_thread.is_alive():
            self.audio_thread = threading.Thread(
                target=lambda: asyncio.run(self._process_audio())
            )
            self.audio_thread.start()

        print("ProcessManager started and audio stream is active.")

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.is_running = False
        self._tts.stop()
        self.tts_buffer = np.array([])

        if self.audio_thread is not None:
            self.audio_thread.join()
            self.audio_thread = None
        print("TTS stopped and buffer cleared.")
        print("ProcessManager stopped.")

    async def _perform_action(self):
        print("Performing action on recorded audio...")
        if self.audio_buffer.size == 0:
            print("No audio to process.")
            return

        try:
            transcript = self.transcriber.transcribe(self.audio_buffer)
            human = transcript["transcript"]["text"].strip()
            print(f"Human: {human}")
            ai_response = await self.llm.invoke(human)
            print(ai_response)  # todo: handle response properly
            ai_reply = ai_response["messages"][-1].content
            print(f"AI: {ai_reply}")
            self.speak(ai_reply)
        except Exception as e:
            print(f"Error in transcription: {e}")
        finally:
            self.audio_buffer = np.array([])  # Ensure buffer is cleared

    async def _process_audio(self):
        while self.is_running:
            try:
                chunk = self.audio_queue.get(timeout=1)
                self.mic_buffer = np.concatenate((self.mic_buffer, chunk.flatten()))

                if self.mic_buffer.size >= 16000:  # Process every second of audio
                    speech_timestamps = self.vad.process_audio_vad(
                        torch.Tensor(self.mic_buffer)
                    )
                    if speech_timestamps:
                        if self.is_speaking():
                            print("Stop tts while speaking")
                            self._tts.stop()

                        print("Detected speech at:", speech_timestamps)
                        self.is_recording = True
                        self.audio_buffer = np.concatenate(
                            (self.audio_buffer, self.mic_buffer), dtype=np.float32
                        )
                    else:
                        if self.is_recording:
                            await self._perform_action()
                            self.is_recording = False
                        print("No speech detected.")

                    self.mic_buffer = np.array([])  # Clear buffer after processing
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in processing audio: {e}")


async def main():
    pm = ProcessManager()
    await pm.init()
    pm.start()
    pm.speak("Hello, I am your AI assistant. How can I help you today?")
    try:
        while pm.is_running:
            cmd = input("Enter 's' to speak, 'q' to quit: ").strip().lower()
            if cmd == "s":
                text = input("Enter text to speak: ")
                pm.speak(text)
            elif cmd == "q":
                break
    except KeyboardInterrupt:
        pass
    finally:
        pm.stop()


if __name__ == "__main__":
    asyncio.run(main())
