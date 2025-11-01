from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from IPython.display import Audio, display
from kokoro import KPipeline


class KokoroTTS:
    def __init__(self, language_code: str = "a"):
        """
        Initialize the AudioGenerator instance.
        This method can be used to set up any necessary configurations or resources.
        """
        self.pipeline = KPipeline(lang_code=language_code)

    def synthesize(self, text: str, voice: str = "af_heart") -> torch.Tensor:
        """
        Generate audio from the given text.

        Args:
            text (str): The text to convert to audio.
            voice (str): The voice to use for the audio generation. Default is 'af_heart'.
        Returns:
            np.ndarray: The generated audio as a numpy array.
        """  # noqa: E501
        generator = self.pipeline(text, voice=voice)
        audios = []
        for i, (gs, ps, audio) in enumerate(generator):
            if i == 0:
                audios.append(audio)
        return torch.tensor(np.concat(audios))

    def speak(
        self,
        text: str,
        voice: str = "af_heart",
        frame_size: int = 512,
        samplerate: int = 24000,
        on_start: Callable[[np.ndarray], None] = lambda x: None,
        on_end: Callable = lambda: None,
        on_speaking: Callable[[np.ndarray], bool] = lambda x: True,
    ):
        """
        Generate and play audio from the given text.

        Args:
            text (str): The text to convert to audio.
            voice (str): The voice to use for the audio generation. Default is 'af_heart'.
        """
        t = text.strip()
        t2 = t.replace("\n", " ")
        print(f"we got: `{text}`, `{t}`, `{t2}`")
        audio = self.synthesize(text.replace("\n", " "), voice)

        # with sf.SoundFile(
        #     "temp.wav", mode="w", samplerate=samplerate, channels=1, subtype="PCM_16"
        # ) as f:
        #     f.write(np.asarray(audio, dtype=np.float32).reshape(-1, 1))

        with sd.OutputStream(
            samplerate=samplerate, channels=1, dtype="float32"
        ) as stream:
            arr = np.asarray(audio, dtype=np.float32).reshape(-1)
            n = arr.shape[0]
            i = 0

            # Stream in small frames so we can check stop_event frequently
            while i < n:
                end = min(i + frame_size, n)
                chunk = arr[i:end].reshape(-1, 1)
                try:
                    res = on_speaking(chunk.copy())
                    if not res:
                        print("TTS stopped.")
                        break
                    stream.write(chunk)
                except Exception as e:
                    print(f"Audio output error: {e}")
                    break
                i += frame_size
        on_speaking(np.array([]))
        on_end()

    def synthesize_to_file(
        self, text: str, file_path: str = "audio.wav", voice: str = "af_heart"
    ) -> str:
        """
        Generate audio from the given text and save it to a single file in a streaming fashion.

        Args:
            text (str): The text to convert to audio.
            file_path (str): The path (with .wav extension) where the audio file will be saved.
            voice (str): The voice to use for the audio generation.

        Returns:
            str: The path to the saved audio file.
        """  # noqa: E501
        generator = self.pipeline(text, voice=voice)

        with sf.SoundFile(
            file_path, mode="w", samplerate=24000, channels=1, subtype="PCM_16"
        ) as f:
            for i, (gs, ps, audio) in enumerate(generator):
                print(i, gs, ps)
                # display(Audio(data=audio, rate=24000, autoplay=i == 0))
                f.write(audio)  # directly write to file without storing in memory

        return file_path

    def test(self):
        """
        Test the audio generation functionality.
        This method can be used to verify that the audio generation works as expected.
        """
        text = """Do you panic when speaking in front of others? Do your words freeze the moment people start listening? Or maybe you just want to sound more confident and clear? Then listen up. There's one simple method that actually works—and you can start right now. It's called the RRR Method: Record, Review, Repeat. First, record yourself speaking for sixty seconds on any topic. Don’t try to be perfect—just speak. Then, review what you said. Notice your tone, body language, pace, and those distracting filler words like "um" and "like." Finally, repeat the process daily. Over time, you'll sound clearer, more confident, and more in control. Want to take it further? Add structure—start with a hook, build with a message, end with a punchline. Use a timer to keep it tight and practice staying on point. And here’s the best part: you can do all of this directly on OrateMe. Get real-time feedback on your voice, pacing, and clarity, and actually track your progress. So if you're ready to level up your speaking skills, OrateMe is the place to start.
"""  # noqa: E501
        import time

        start_time = time.time()
        self.synthesize_to_file(text, "test_audio.wav", voice="af_heart")
        end_time = time.time()
        print(f"Audio generation took {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    # Example usage
    audio_gen = KokoroTTS()
    audio_gen.test()
    # You can also generate audio from a specific text
    # audio = audio_gen.generate_audio("Hello, this is a test.")
    # display(Audio(audio.numpy(), rate=24000))
