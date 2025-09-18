import whisper


class Transcriber:
    def __init__(self):
        self.model = whisper.load_model("base.en")

    def transcribe(self, audio_file: str, word_timestamps: bool = True) -> dict:
        return self.model.transcribe(audio_file, word_timestamps=word_timestamps)
