import queue
import threading

import numpy as np
import sounddevice as sd
from faster_whisper_transcriber import FasterWhisperTranscriber
from kokoro_tts import KokoroTTS
from llm import model
from scipy.io.wavfile import write
from silero_vad import get_speech_timestamps, load_silero_vad

audio_queue = queue.Queue()
vad_model = load_silero_vad()
transcriber = FasterWhisperTranscriber()
tts = KokoroTTS()

is_running = True
is_recording = False


def audio_callback(indata, frames, time, status):
    if status:
        print(f"Recording status: {status}")
    audio_queue.put(indata.copy())


stream = sd.InputStream(
    samplerate=16000,
    channels=1,
    dtype="float32",
    callback=audio_callback,
    device=None,
    blocksize=512,
)

stream.start()


audio = np.array([])


def process_audio():
    global is_running, is_recording, audio
    buffer = np.array([], dtype=np.float32)
    dir = "recordings"
    while is_running:
        try:
            chunk = audio_queue.get(timeout=1)
            buffer = np.concatenate([buffer, chunk.flatten()])
            if len(buffer) > 16000:  # Process every second
                print(f"Processing {len(buffer)} samples")
                speech_timestamps = get_speech_timestamps(
                    buffer, vad_model, sampling_rate=16000, return_seconds=True
                )
                if speech_timestamps:
                    print("Detected speech at:", speech_timestamps)
                    # save audio segment
                    # for segment in speech_timestamps:
                    #     start_sample = int(segment["start"] * 16000)
                    #     end_sample = int(segment["end"] * 16000)
                    #     audio_segment = buffer[start_sample:end_sample]
                    #     filename = f"{dir}/speech_{start_sample}_{end_sample}.wav"
                    #     write(filename, 16000, audio_segment)
                    # print(f"Saved {filename}")
                    is_recording = True
                    audio = np.concatenate([audio, buffer], dtype=np.float32)

                else:
                    print("No speech detected.")
                    if is_recording:
                        print(len(audio))
                        write(f"{dir}/speech_end.wav", 16000, audio)
                        print(f"Saved {dir}/speech_end.wav")
                        transcript = transcriber.transcribe(f"{dir}/speech_end.wav")
                        user = transcript["transcript"]["text"]
                        ai = model.invoke(user).content
                        print("User:", user)
                        print("AI:", ai)
                        tts.speak(str(ai))

                        is_recording = False
                        audio = np.array([], dtype=np.float32)
                        # reset buffer
                buffer = np.array([], dtype=np.float32)  # Reset buffer after processing
        except queue.Empty:
            continue


thread = threading.Thread(target=process_audio, daemon=True)
thread.start()
import time

while True:
    try:
        time.sleep(0.1)
    except KeyboardInterrupt:
        is_running = False
        break
