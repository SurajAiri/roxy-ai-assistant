import queue
import threading

import numpy as np
import sounddevice as sd
from faster_whisper_transcriber import FasterWhisperTranscriber
from kokoro_tts import KokoroTTS
from llm import model
from prx_pyaec import Aec
from scipy.io.wavfile import write
from silero_vad import get_speech_timestamps, load_silero_vad

audio_queue = queue.Queue()
tts_buffer = np.array([])
vad_model = load_silero_vad()
transcriber = FasterWhisperTranscriber()
tts = KokoroTTS()
aec = Aec(1024, int(16000 * 0.4), 16000, True)


is_running = True
is_recording = False
is_speaking = False


def audio_callback(indata, frames, time, status):
    if status:
        print(f"Recording status: {status}")
    try:
        if tts_buffer.size == indata.size:
            print("calling aec: ")
            mic = np.frombuffer(indata, dtype=np.int16)
            speaker = np.frombuffer(tts_buffer, dtype=np.int16)
            print(mic.size, speaker.size)
            processed = aec.cancel_echo(mic, speaker)
            audio_queue.put(np.array(processed, dtype=np.float32))
        else:
            audio_queue.put(indata.copy())
    except Exception as e:
        print(f"Error in audio callback: {e}")


def on_tts_speaking(data: np.ndarray):
    global tts_buffer, is_speaking
    tts_buffer = data.copy()
    return is_speaking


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
    global is_running, is_recording, audio, is_speaking
    buffer = np.array([], dtype=np.float32)
    dir = "recordings"
    while is_running:
        try:
            chunk = audio_queue.get(timeout=1)
            buffer = np.concatenate([buffer, chunk.flatten()])
            if len(buffer) > 16000:  # Process every second
                # print(f"Processing {len(buffer)} samples")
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
                    # print("No speech detected.")
                    if is_recording:
                        print(len(audio))
                        write(f"{dir}/speech_end.wav", 16000, audio)
                        print(f"Saved {dir}/speech_end.wav")
                        transcript = transcriber.transcribe(f"{dir}/speech_end.wav")
                        user = transcript["transcript"]["text"]
                        ai = model.invoke(user).content
                        print("User:", user)
                        print("AI:", ai, type(ai))
                        is_speaking = True
                        tts.speak(str(ai), on_speaking=on_tts_speaking)

                        is_recording = False
                        audio = np.array([], dtype=np.float32)
                        # reset buffer
                buffer = np.array([], dtype=np.float32)  # Reset buffer after processing
        except queue.Empty:
            continue


thread = threading.Thread(target=process_audio, daemon=True)
thread.start()
import time

print("speak: ")

while True:
    try:
        time.sleep(0.1)
        if is_speaking:
            inp = input("press 'q' to stop speaking: ")
            if inp == "q":
                is_speaking = False
    except KeyboardInterrupt:
        is_running = False
        break
