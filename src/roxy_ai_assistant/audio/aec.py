import numpy as np
from prx_pyaec import Aec


class AEC:
    def __init__(
        self,
        frame_size: int = 512,
        filter_length: int = int(16000 * 0.4),
        sample_rate: int = 16000,
        enable_preprocess: bool = True,
    ):
        self.aec = Aec(frame_size, filter_length, sample_rate, enable_preprocess)

    def cancel_echo(self, mic_data: np.ndarray, speaker_data: np.ndarray) -> np.ndarray:
        """
        Cancel echo from mic signal using speaker signal.

        Parameters
        ----------
        mic: np.ndarray
            microphone signal
        speaker: np.ndarray
            speaker signal

        Returns
        ----------
        processed: np.ndarray
            processed microphone signal with echo cancelled
        """
        try:
            mic = np.frombuffer(mic_data, dtype=np.int16)
            speaker = np.frombuffer(speaker_data, dtype=np.int16)
            return np.array(self.aec.cancel_echo(mic, speaker), dtype=np.float32)
        except Exception as e:
            print(f"Error in AEC cancel_echo: {e}")
            return mic_data
