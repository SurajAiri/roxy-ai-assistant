import sys
import time

import numpy as np
import pyaudio
import soundfile as sf
from prx_pyaec import Aec

# Parameters
frame_size = 160  # 0.01s at 16kHz
sample_rate = 16000
filter_length = int(sample_rate * 0.4)  # adjust if echo remains
aec = Aec(frame_size, filter_length, sample_rate, True)

# CLI args
song_path, out_path, echo_cancellation = sys.argv[1], sys.argv[2], sys.argv[3]

# Load audio and ensure mono
song_samples, _ = sf.read(song_path, dtype="int16", always_2d=True)
song_samples = song_samples[:, 0]

# Init PyAudio
p = pyaudio.PyAudio()
input_stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=sample_rate,
    input=True,
    frames_per_buffer=frame_size,
)
output_stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=sample_rate,
    output=True,
    frames_per_buffer=frame_size,
)


def process_audio(duration=10):
    start_time = time.time()
    output_frames = []
    global song_samples

    while len(song_samples) > frame_size and (time.time() - start_time) < duration:
        try:
            in_data = input_stream.read(frame_size, exception_on_overflow=False)
        except IOError:
            continue
        in_samples = np.frombuffer(in_data, dtype="int16")

        song_frame = song_samples[:frame_size]
        song_samples = song_samples[frame_size:]

        if echo_cancellation.lower() == "on":
            processed_frame = aec.cancel_echo(in_samples, song_frame)
        else:
            processed_frame = in_samples

        output_frames.append(processed_frame)
        output_stream.write(song_frame.tobytes())

    output = np.concatenate(output_frames).astype(np.int16)
    sf.write(out_path, output, sample_rate)
    print(f"Created {out_path}")


process_audio(duration=10)

# Cleanup
input_stream.stop_stream()
input_stream.close()
output_stream.stop_stream()
output_stream.close()
p.terminate()
