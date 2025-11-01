from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

model = load_silero_vad()
wav = read_audio("with-vocal.mp3")
speech_timestamps = get_speech_timestamps(
    wav,
    model,
    return_seconds=True,  # Return speech timestamps in seconds (default is samples)
)
print(speech_timestamps)
