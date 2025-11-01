import threading
import time
from typing import Optional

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

    def _speak_worker(self, text: str, voice: str):
        """Worker method that runs in separate thread"""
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


# Advanced AI Assistant TTS with Voice Activity Detection integration
class AIAssistantTTS:
    def __init__(self):
        self.tts = InterruptibleKokoroTTS()
        self.user_interrupted = False
        self.interrupt_callbacks = []

    def speak_response(self, text: str, voice: str = "af_heart"):
        """Speak AI response, but allow interruption"""
        # Optional: only print AI text if you want to see what's being spoken
        # print(f"AI: {text}")
        self.user_interrupted = False
        self.tts.speak(text, voice=voice)

    def handle_user_interrupt(self):
        """Call this when user starts speaking/interrupting"""
        if self.tts.is_currently_speaking():
            self.user_interrupted = True
            self.tts.stop()  # Silent stop

            # Call any registered interrupt callbacks
            for callback in self.interrupt_callbacks:
                try:
                    callback()
                except Exception as e:
                    print(f"Interrupt callback error: {e}")

    def add_interrupt_callback(self, callback):
        """Add callback to be called when user interrupts"""
        self.interrupt_callbacks.append(callback)

    def is_speaking(self):
        return self.tts.is_currently_speaking()

    def wait_for_completion(self):
        """Wait for current speech to complete"""
        self.tts.wait_until_done()


# Integration example with voice activity detection
class VoiceActivityDetector:
    """Mock VAD - replace with your actual VAD implementation"""

    def __init__(self, callback):
        self.callback = callback
        self.monitoring = False
        self.monitor_thread = None

    def start_monitoring(self):
        """Start monitoring for voice activity"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_worker, daemon=True)
        self.monitor_thread.start()

    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)

    def _monitor_worker(self):
        """Mock voice activity monitoring - replace with real VAD"""
        while self.monitoring:
            time.sleep(0.1)  # Check every 100ms
            # In real implementation, check microphone input for voice activity
            # if voice_detected:
            #     self.callback()


# Complete AI Assistant with interruption
class SmartAIAssistant:
    def __init__(self):
        self.tts = AIAssistantTTS()
        self.vad = VoiceActivityDetector(self.tts.handle_user_interrupt)

        # Add callback for when user interrupts
        self.tts.add_interrupt_callback(self.on_user_interrupt)

    def on_user_interrupt(self):
        """Handle what happens when user interrupts"""
        # Silent operation - no print statements
        # Here you could:
        # - Start speech recognition
        # - Switch to listening mode
        # - Update UI to show listening state
        pass

    def speak(self, text: str, voice: str = "af_heart"):
        """Speak and monitor for interruptions"""
        # Start voice activity monitoring
        self.vad.start_monitoring()

        # Speak the text
        self.tts.speak_response(text, voice=voice)

        # Wait for completion or interruption
        self.tts.wait_for_completion()

        # Stop monitoring
        self.vad.stop_monitoring()

    def stop_speaking(self):
        """Manually stop speaking"""
        self.tts.handle_user_interrupt()


if __name__ == "__main__":
    # Example 1: Basic interruption
    tts = InterruptibleKokoroTTS()

    print("Starting long speech...")
    long_text = """
    This is a very long speech that demonstrates the interruptible TTS system.
    You can stop this speech at any time by calling the stop method.
    The speech will continue for a while to show how interruption works.
    This could be useful in an AI assistant where users might want to interrupt
    the assistant's response to ask a new question or provide feedback.
    """

    tts.speak(long_text)

    # Simulate user interruption after 3 seconds
    time.sleep(3)
    print("\nSimulating user interrupt...")
    tts.stop()

    time.sleep(1)

    # Example 2: AI Assistant usage
    print("\n" + "=" * 50)
    print("AI Assistant Example:")

    assistant = AIAssistantTTS()

    # AI starts speaking
    assistant.speak_response(
        "Hello! I'm your AI assistant. I can help you with various tasks. "
        "Feel free to interrupt me at any time if you have questions or need assistance."
    )

    # Simulate user interrupt after 2 seconds
    time.sleep(2)
    assistant.handle_user_interrupt()

    time.sleep(1)

    # AI speaks again
    assistant.speak_response("How can I help you today?")

    # Wait for completion
    assistant.tts.wait_until_done()
    print("Demo completed!")
