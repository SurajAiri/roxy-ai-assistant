# # https://github.com/OHF-Voice/piper1-gpl.git

# import wave
# from piper import PiperVoice

# voice = PiperVoice.load("artifacts/piper_voice/ne_NP-chitwan-medium.onnx")
# # voice = PiperVoice.load("artifacts/piper_voice/en_US-lessac-medium.onnx")
# with wave.open("test.wav", "wb") as wav_file:
#     voice.synthesize_wav("oee sunna na k xa tyaro haal khabar", wav_file)
import io
import queue
import threading
import time
import wave

import numpy as np
import pyaudio
from piper import PiperVoice


class RealtimePiperTTS:
    def __init__(self, model_path="artifacts/piper_voice/ne_NP-chitwan-medium.onnx"):
        # Load voice model once at initialization
        self.voice = PiperVoice.load(model_path)

        # Audio parameters
        self.sample_rate = 22050  # Piper's default sample rate
        self.chunk_size = 1024  # Small chunks for low latency

        # Initialize PyAudio
        self.p = pyaudio.PyAudio()
        self.stream = None

        # Threading for real-time processing
        self.audio_queue = queue.Queue(maxsize=10)  # Limit queue size
        self.is_playing = False
        self.playback_thread = None

        self._setup_audio_stream()

    def _setup_audio_stream(self):
        """Setup audio output stream with minimal latency settings"""
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=self.chunk_size,
            # Reduce latency with smaller buffers
            output_device_index=None,  # Use default device
            # stream_callback=None  # We'll use blocking mode for simplicity
        )

    def _audio_playback_worker(self):
        """Background thread for audio playback"""
        while self.is_playing:
            try:
                audio_data = self.audio_queue.get(timeout=0.1)
                if audio_data is None:  # Stop signal
                    break

                # Convert float32 to int16 for PyAudio
                if audio_data.dtype == np.float32:
                    audio_data = (audio_data * 32767).astype(np.int16)

                # Play audio in chunks
                audio_bytes = audio_data.tobytes()
                for i in range(
                    0, len(audio_bytes), self.chunk_size * 2
                ):  # 2 bytes per sample
                    chunk = audio_bytes[i : i + self.chunk_size * 2]
                    self.stream.write(chunk)

            except queue.Empty:
                continue
            except Exception as e:
                print(f"Playback error: {e}")

    def synthesize_and_play(self, text):
        """Synthesize text and play immediately with minimal latency"""
        start_time = time.time()

        # Generate audio data
        audio_data = self.voice.synthesize(text)

        synthesis_time = time.time() - start_time
        print(f"Synthesis time: {synthesis_time:.3f}s")

        # Convert to numpy array if needed
        if isinstance(audio_data, list):
            audio_data = np.array(audio_data, dtype=np.float32)

        # Start playback thread if not running
        if not self.is_playing:
            self.is_playing = True
            self.playback_thread = threading.Thread(
                target=self._audio_playback_worker, daemon=True
            )
            self.playback_thread.start()

        # Queue audio for playback
        try:
            self.audio_queue.put_nowait(audio_data)
            total_time = time.time() - start_time
            print(f"Total latency: {total_time:.3f}s")
        except queue.Full:
            print("Audio queue full, dropping audio")

    def synthesize_streaming(self, text, chunk_words=5):
        """Stream synthesis by processing text in smaller chunks"""
        words = text.split()

        for i in range(0, len(words), chunk_words):
            chunk = " ".join(words[i : i + chunk_words])
            self.synthesize_and_play(chunk)
            # Small delay to prevent overwhelming the queue
            time.sleep(0.01)

    def stop(self):
        """Stop playback and cleanup"""
        self.is_playing = False
        if self.playback_thread and self.playback_thread.is_alive():
            # Signal stop
            try:
                self.audio_queue.put_nowait(None)
            except queue.Full:
                pass
            self.playback_thread.join(timeout=1)

    def __del__(self):
        self.cleanup()

    def cleanup(self):
        """Clean up resources"""
        self.stop()
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if hasattr(self, "p"):
            self.p.terminate()


# Alternative: Direct streaming approach for even lower latency
class StreamingPiperTTS:
    def __init__(self, model_path="artifacts/piper_voice/ne_NP-chitwan-medium.onnx"):
        self.voice = PiperVoice.load(model_path)
        self.sample_rate = 22050

        # Initialize PyAudio with minimal latency
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=512,  # Very small buffer for minimal latency
        )

    def synthesize_and_play_direct(self, text):
        """Direct synthesis and playback without buffering"""
        start_time = time.time()

        # Use in-memory buffer for synthesis
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)

            # Synthesize directly to buffer
            self.voice.synthesize_wav(text, wav_file)

        # Read audio data
        buffer.seek(0)
        with wave.open(buffer, "rb") as wav_file:
            audio_data = wav_file.readframes(wav_file.getnframes())

        synthesis_time = time.time() - start_time
        print(f"Direct synthesis time: {synthesis_time:.3f}s")

        # Play immediately
        self.stream.write(audio_data)

        total_time = time.time() - start_time
        print(f"Total direct latency: {total_time:.3f}s")

    def cleanup(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()


# Usage examples
if __name__ == "__main__":
    # Method 1: Threaded approach with queue
    print("Testing threaded approach...")
    tts = RealtimePiperTTS()

    # Single synthesis
    tts.synthesize_and_play("oee sunna na k xa tyaro haal khabar")
    time.sleep(3)  # Wait for playback

    # Streaming synthesis
    long_text = "यो एक लामो वाक्य हो जुन साना भागहरूमा विभाजित गरिनेछ।"
    tts.synthesize_streaming(long_text)
    time.sleep(5)

    tts.cleanup()

    print("\nTesting direct approach...")
    # Method 2: Direct approach for minimal latency
    direct_tts = StreamingPiperTTS()
    direct_tts.synthesize_and_play_direct("oee sunna na k xa tyaro haal khabar")
    time.sleep(3)

    direct_tts.cleanup()

# Performance optimization tips:
"""
1. Model Loading:
   - Load the model once at startup, not for each synthesis
   - Consider using faster models if available (small/low quality vs medium/high)

2. Audio Settings:
   - Use smaller frame buffers (512-1024 samples)
   - Match sample rates exactly (avoid resampling)
   - Use blocking audio I/O for predictable latency

3. Text Processing:
   - Pre-process text to remove unnecessary characters
   - Split long text into smaller chunks for streaming
   - Use text normalization for consistent results

4. System Optimization:
   - Run with higher process priority
   - Disable power management on audio devices
   - Use dedicated audio threads
   - Consider using ASIO drivers on Windows

5. Memory Management:
   - Pre-allocate buffers
   - Use memory pools for audio data
   - Minimize garbage collection
"""
