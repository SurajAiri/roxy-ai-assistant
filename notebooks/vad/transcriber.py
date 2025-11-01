from collections.abc import Iterable

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.transcribe import Segment, TranscriptionInfo


class StreamingFasterWhisperTranscriber:
    def __init__(
        self,
        model: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        sample_rate: int = 16000,
    ):
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.sample_rate = sample_rate
        self.buffer = np.array([], dtype=np.float32)
        self.running_offset = 0.0  # seconds offset across chunks

    def push_audio(self, audio_chunk: np.ndarray):
        """
        Push raw float32 mono audio samples (16 kHz recommended).
        """
        self.buffer = np.concatenate([self.buffer, audio_chunk])

    def transcribe_buffer(
        self,
        beam_size: int = 5,
        word_timestamp: bool = False,
        min_chunk_sec: float = 2.0,
    ) -> dict | None:
        """
        If enough audio is buffered, run Whisper on it.
        Returns formatted transcript or None if not enough data yet.
        """
        # Only process if we have enough audio for a chunk
        required_samples = int(min_chunk_sec * self.sample_rate)
        if len(self.buffer) < required_samples:
            return None

        # Take the current buffer and reset
        chunk = self.buffer.copy()
        self.buffer = np.array([], dtype=np.float32)

        segments, info = self.model.transcribe(
            chunk,
            beam_size=beam_size,
            word_timestamps=word_timestamp,
            language="en",  # force language if you want speed
        )

        # Adjust timestamps with running offset
        result = self.__format_transcript(segments, info, offset=self.running_offset)

        # Update offset
        if len(chunk) > 0:
            self.running_offset += len(chunk) / self.sample_rate
        print(result)
        return result

    def __format_transcript(
        self, segments: Iterable[Segment], info: TranscriptionInfo, offset: float
    ) -> dict:
        return {
            "info": {
                "language": info.language,
                "language_probability": info.language_probability,
            },
            "segments": [
                {
                    "start": segment.start + offset,
                    "end": segment.end + offset,
                    "text": segment.text,
                    "probability": segment.avg_logprob,
                    "words": [
                        {
                            "start": word.start + offset,
                            "end": word.end + offset,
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
        }
