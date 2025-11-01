import torch
from silero_vad import get_speech_timestamps, load_silero_vad, read_audio


# just wrapper for silero vad model no extra work
class SileroVADModel:
    def __init__(self, sample_rate=16000, block_size=512, device=None):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.model = load_silero_vad()

    def process_audio_vad(self, audio: torch.Tensor) -> list[dict]:
        """
        Process audio and return speech timestamps.

        Parameters
        ----------
        audio: torch.Tensor
            audio tensor to process

        Returns
        ----------
        speeches: list of dicts
            list containing ends and beginnings of speech chunks (samples or seconds based on return_seconds)
        """
        return get_speech_timestamps(
            audio,
            self.model,
            sampling_rate=self.sample_rate,
            return_seconds=True,
        )
