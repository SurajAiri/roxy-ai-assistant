import queue
import threading

import numpy as np
import sounddevice as sd
from silero_vad import get_speech_timestamps, load_silero_vad


class BackgroundVADRecorder:
    def __init__(self, sample_rate=16000, block_size=512, device=None):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.audio_queue = queue.Queue()
        self.is_running = False

        # Load Silero VAD model
        self.vad_model = load_silero_vad()

    def _callback(self, indata, frames, time, status):
        if status:
            print(f"Recording status: {status}")
        # Put audio block into queue
        self.audio_queue.put(indata.copy())

    def start(self):
        """Start background recording in a thread."""
        if self.is_running:
            return

        self.is_running = True
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            device=self.device,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self.stream.start()

        # Start processing thread
        self.thread = threading.Thread(target=self._process_audio, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop recording and processing."""
        self.is_running = False
        if hasattr(self, "stream"):
            self.stream.stop()
            self.stream.close()

    def _process_audio(self):
        """Consume audio chunks and run VAD detection."""
        buffer = np.array([], dtype=np.float32)

        while self.is_running:
            try:
                chunk = self.audio_queue.get(timeout=1)
                buffer = np.concatenate([buffer, chunk.flatten()])

                # Process in ~1s chunks for better VAD detection
                if len(buffer) >= self.sample_rate:
                    speech_timestamps = get_speech_timestamps(
                        buffer,
                        self.vad_model,
                        sampling_rate=self.sample_rate,
                        return_seconds=True,
                    )

                    if speech_timestamps:
                        print("🔊 Speech detected:", speech_timestamps)
                    else:
                        print("🤫 No speech")

                    # Reset buffer
                    buffer = np.array([], dtype=np.float32)

            except queue.Empty:
                continue


if __name__ == "__main__":
    recorder = BackgroundVADRecorder()
    recorder.start()

    print("Listening... Press Ctrl+C to stop.")
    try:
        while True:
            pass
    except KeyboardInterrupt:
        recorder.stop()
        print("Stopped.")
