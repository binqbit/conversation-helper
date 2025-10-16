from __future__ import annotations

import io
import itertools
import math
import queue
import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np
import pyaudio
import wave

FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 22050
CHUNK_SIZE = 1024
CHUNKS_PER_SECOND = RATE / CHUNK_SIZE

MIN_SPEECH_SECONDS = 1.0
MAX_TRAILING_SILENCE_SECONDS = 0.6
ENERGY_HISTORY_SECONDS = 3.0
ENERGY_THRESHOLD_MULTIPLIER = 2.2
ABSOLUTE_MIN_ENERGY = 150.0
SPEECH_CONTINUATION_RATIO = 0.55


@dataclass
class SpeechSegment:
    audio_bytes: bytes
    duration_seconds: float
    sequence_id: int


def _calculate_energy(audio_chunk: np.ndarray) -> float:
    if audio_chunk.size == 0:
        return 0.0
    energy = float(np.abs(audio_chunk).mean())
    return 0.0 if math.isnan(energy) else energy


def _default_energy_history() -> Deque[float]:
    history_size = max(1, int(ENERGY_HISTORY_SECONDS * CHUNKS_PER_SECOND))
    return deque([ABSOLUTE_MIN_ENERGY] * history_size, maxlen=history_size)


def _determine_threshold(energy_history: Deque[float]) -> float:
    if not energy_history:
        return ABSOLUTE_MIN_ENERGY
    median_energy = float(np.median(np.array(energy_history)))
    dynamic_threshold = median_energy * ENERGY_THRESHOLD_MULTIPLIER
    return max(dynamic_threshold, ABSOLUTE_MIN_ENERGY)


def _encode_wave(frames: list[bytes], sample_width: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(sample_width)
        wf.setframerate(RATE)
        wf.writeframes(b"".join(frames))
    return buffer.getvalue()


class ContinuousSpeechListener:
    def __init__(self, output_queue: "queue.Queue[SpeechSegment]", *, device_index: Optional[int] = None) -> None:
        self._output_queue = output_queue
        self._device_index = device_index
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="SpeechListener", daemon=True)
        self._counter = itertools.count(start=1)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join()

    def _run(self) -> None:
        audio_interface = pyaudio.PyAudio()
        sample_width = audio_interface.get_sample_size(FORMAT)

        stream = None
        try:
            stream = audio_interface.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
                start=True,
                stream_callback=None,
                input_device_index=self._device_index,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Unable to open audio stream: {exc}")
            audio_interface.terminate()
            return

        energy_history = _default_energy_history()
        speech_frames: list[bytes] = []
        speech_active = False
        trailing_silence_chunks = 0
        min_required_samples = int(RATE * MIN_SPEECH_SECONDS)
        max_trailing_silence_chunks = max(1, int(MAX_TRAILING_SILENCE_SECONDS * CHUNKS_PER_SECOND))

        try:
            while not self._stop_event.is_set():
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                if not data:
                    continue

                audio_array = np.frombuffer(data, dtype=np.int16)
                energy = _calculate_energy(audio_array)
                threshold = _determine_threshold(energy_history)
                continuation_threshold = threshold * SPEECH_CONTINUATION_RATIO

                if energy >= threshold:
                    if not speech_active:
                        speech_active = True
                        speech_frames = []
                        trailing_silence_chunks = 0
                        print("Speech detected.")
                    speech_frames.append(data)
                    trailing_silence_chunks = 0
                    continue

                if speech_active and energy >= continuation_threshold:
                    speech_frames.append(data)
                    trailing_silence_chunks = 0
                    continue

                energy_history.append(energy)

                if speech_active:
                    speech_frames.append(data)
                    trailing_silence_chunks += 1

                    if trailing_silence_chunks >= max_trailing_silence_chunks:
                        speech_active = False
                        segment_bytes = b"".join(speech_frames)
                        total_samples = len(segment_bytes) // 2  # 2 bytes per sample (paInt16)
                        if total_samples >= min_required_samples:
                            duration_seconds = total_samples / RATE
                            audio_bytes = _encode_wave(speech_frames, sample_width)
                            sequence_id = next(self._counter)
                            segment = SpeechSegment(
                                audio_bytes=audio_bytes,
                                duration_seconds=duration_seconds,
                                sequence_id=sequence_id,
                            )
                            while not self._stop_event.is_set():
                                try:
                                    self._output_queue.put(segment, timeout=0.5)
                                    break
                                except queue.Full:
                                    continue
                            print(f"Segment #{sequence_id} captured ({duration_seconds:.1f}s).")
                        else:
                            print("Discarded short noise segment.")

                        speech_frames = []
                        trailing_silence_chunks = 0
        except Exception as exc:  # noqa: BLE001
            print(f"Speech listener error: {exc}")
        finally:
            if stream is not None:
                if stream.is_active():
                    stream.stop_stream()
                stream.close()
            audio_interface.terminate()


__all__ = ["ContinuousSpeechListener", "SpeechSegment"]
