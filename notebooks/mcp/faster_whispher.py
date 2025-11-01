from faster_whisper import WhisperModel

model_size = "base.en"


# todo: properly encapsulate this in a class
# Run on GPU with FP16
model = WhisperModel(model_size, device="cpu", compute_type="int8")

# or run on GPU with INT8
# model = WhisperModel(model_size, device="cuda", compute_type="int8_float16")
# or run on CPU with INT8
# model = WhisperModel(model_size, device="cpu", compute_type="int8")

segments, info = model.transcribe(
    "../../test_audio.wav", beam_size=5, word_timestamps=True
)

print(
    "Detected language '%s' with probability %f"
    % (info.language, info.language_probability)
)

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))

segment = next(iter(segments))

for word in segment.words:
    print(
        "[%.3fs -> %.3fs] %s" % (word.start, word.end, word.word)
    )  # word.word includes a leading space except for the first word
