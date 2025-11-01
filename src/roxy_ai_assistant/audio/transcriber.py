from collections.abc import Iterable

from faster_whisper import WhisperModel
from faster_whisper.transcribe import Segment, TranscriptionInfo
import numpy as np


class FasterWhisperTranscriber:
    def __init__(
        self,
        model: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(
        self,
        audio_file: str | np.ndarray,
        beam_size: int = 5,
        word_timestamp: bool = False,
    ) -> dict:
        segments, info = self.model.transcribe(
            audio_file, beam_size=beam_size, word_timestamps=word_timestamp
        )
        return self.__format_transcript(segments, info)

    def __format_transcript(
        self, segments: Iterable[Segment], info: TranscriptionInfo
    ) -> dict:
        transcript = {
            "info": {
                "language": info.language,
                "language_probability": info.language_probability,
            },
            # list comprehension to convert segments to dicts
            "transcript": {
                # "text": " ".join([segment.text for segment in segments]),
                "segments": [
                    {
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text,
                        "probability": segment.avg_logprob,
                        # list comprehension to convert words to dicts with stripped words
                        # and null if no words
                        "words": [
                            {
                                "start": word.start,
                                "end": word.end,
                                "word": word.word.strip(),
                                "probability": word.probability,
                            }
                            for word in segment.words
                        ]
                        if segment.words
                        else None,
                    }
                    for segment in segments
                ],
            },
        }
        segments = transcript["transcript"]["segments"]
        transcript["transcript"]["text"] = " ".join(
            segment["text"] for segment in segments
        )
        return transcript


if __name__ == "__main__":
    transcriber = FasterWhisperTranscriber()
    result = transcriber.transcribe(
        "test_audio.wav",  # word_timestamp=True
    )
    # print(result)
    import json

    print(json.dumps(result, indent=2))
