"""
Gunshot acoustic simulator.

Generates synthetic multi-channel audio that mimics a gunshot recorded by an
8-microphone array. Per-channel delays, attenuation, and additive noise are
applied so the existing TDoA localizer and amplitude detector can process the
signal exactly as they would real audio.

This exists so the system can be demoed (and tested) on any laptop that does
not have an 8-channel audio interface attached.

Author: Sai Harshavardhan
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    # Prefer the localizer's MicrophonePosition since that is the type the
    # pipeline's downstream consumers expect.
    from tdoa_localizer import MicrophonePosition as _MicPos
except Exception:  # pragma: no cover - only hit in very stripped-down envs
    from dataclasses import dataclass as _dc

    @_dc
    class _MicPos:  # type: ignore[no-redef]
        id: int
        x: float
        y: float
        z: float = 0.0


MicLike = _MicPos


@dataclass
class SimulatedShot:
    """Result container returned by the simulator."""
    audio: np.ndarray                       # shape (samples, channels), float32
    sample_rate: int
    source_position: Tuple[float, float, float]
    mic_positions: List[MicLike]
    per_mic_delay_seconds: List[float]
    per_mic_distance_m: List[float]
    snr_db: float
    duration_s: float


class GunshotSimulator:
    """Generate realistic multi-channel gunshot audio.

    The waveform is modelled as a sharp exponentially-decaying transient
    (approximating the muzzle blast) plus a brief higher-frequency burst.
    Per microphone we apply:
      - propagation delay  = distance / sound_speed
      - distance attenuation ~ 1/r
      - independent gaussian noise (so SNR is controllable)
    """

    # Frequency content of the simulated muzzle blast. These are intentionally
    # inside the band-pass that `CrossCorrelationTDoALocalizer` applies
    # (100 Hz - 8 kHz) so the correlator sees meaningful signal.
    MAIN_FREQUENCIES_HZ: Tuple[float, ...] = (250.0, 800.0, 2400.0)

    def __init__(
        self,
        mic_positions: Sequence[MicLike],
        sample_rate: int = 48000,
        sound_speed: float = 343.0,
        buffer_duration: float = 0.25,
        noise_level: float = 0.005,
        reference_amplitude: float = 0.9,
        reference_distance_m: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        if len(mic_positions) < 3:
            raise ValueError("Need at least 3 microphones to simulate TDoA.")
        self.mic_positions: List[MicLike] = list(mic_positions)
        self.sample_rate = int(sample_rate)
        self.sound_speed = float(sound_speed)
        self.buffer_duration = float(buffer_duration)
        self.noise_level = float(noise_level)
        self.reference_amplitude = float(reference_amplitude)
        self.reference_distance_m = max(float(reference_distance_m), 1e-3)
        self._rng = np.random.default_rng(seed)

    # ---- public API ------------------------------------------------------

    def simulate(
        self,
        source: Sequence[float],
        *,
        start_offset_s: float = 0.04,
        snr_db: Optional[float] = None,
    ) -> SimulatedShot:
        """Produce a single simulated gunshot.

        Args:
            source: (x, y, z) position of the shooter in metres.
            start_offset_s: Seconds of silence/noise before the shot arrives
                at the nearest mic. Keeps the transient away from buffer
                edges so the detector's rise-time analysis works well.
            snr_db: If provided, scales the noise floor so the reference
                (nearest mic) channel sees roughly this signal-to-noise
                ratio. Otherwise the constructor's `noise_level` is used.

        Returns:
            SimulatedShot with audio shaped (samples, num_mics).
        """
        src = np.asarray(source, dtype=np.float64)
        if src.shape[0] == 2:
            src = np.array([src[0], src[1], 0.0])
        if src.shape[0] != 3:
            raise ValueError("source must be (x, y) or (x, y, z).")

        num_samples = int(self.buffer_duration * self.sample_rate)
        num_channels = len(self.mic_positions)
        audio = np.zeros((num_samples, num_channels), dtype=np.float32)

        # Build a mono gunshot waveform once, then delay/attenuate per mic.
        template = self._make_gunshot_template()

        distances = []
        delays = []
        for ch, mic in enumerate(self.mic_positions):
            mx, my, mz = float(mic.x), float(mic.y), float(getattr(mic, "z", 0.0))
            dx, dy, dz = src[0] - mx, src[1] - my, src[2] - mz
            distance = float(np.sqrt(dx * dx + dy * dy + dz * dz))
            distance = max(distance, 1e-3)
            delay_s = distance / self.sound_speed
            distances.append(distance)
            delays.append(delay_s)

        # Normalise so the earliest-arriving mic sees `start_offset_s` of
        # silence, then everyone is offset relative to that.
        min_delay = min(delays)
        relative_delays = [d - min_delay + start_offset_s for d in delays]

        # Attenuation reference = distance of the closest mic
        ref_distance = max(min(distances), self.reference_distance_m)

        for ch, (distance, rel_delay) in enumerate(zip(distances, relative_delays)):
            start_sample = int(round(rel_delay * self.sample_rate))
            if start_sample >= num_samples:
                continue
            amp = self.reference_amplitude * (ref_distance / distance)
            end_sample = min(start_sample + template.size, num_samples)
            length = end_sample - start_sample
            audio[start_sample:end_sample, ch] += (amp * template[:length]).astype(
                np.float32
            )

        # Determine noise level.
        if snr_db is not None:
            # Approx: peak of closest-mic signal / desired linear SNR.
            peak_ref = self.reference_amplitude
            noise_std = peak_ref / (10.0 ** (snr_db / 20.0))
        else:
            noise_std = self.noise_level

        noise = self._rng.normal(
            0.0, noise_std, size=(num_samples, num_channels)
        ).astype(np.float32)
        audio += noise

        # Clip to [-1, 1] since downstream code assumes normalised PCM.
        np.clip(audio, -1.0, 1.0, out=audio)

        effective_snr_db = 20.0 * float(
            np.log10(max(self.reference_amplitude, 1e-12) / max(noise_std, 1e-12))
        )

        return SimulatedShot(
            audio=audio,
            sample_rate=self.sample_rate,
            source_position=(float(src[0]), float(src[1]), float(src[2])),
            mic_positions=list(self.mic_positions),
            per_mic_delay_seconds=delays,
            per_mic_distance_m=distances,
            snr_db=effective_snr_db,
            duration_s=self.buffer_duration,
        )

    # ---- internals -------------------------------------------------------

    def _make_gunshot_template(self) -> np.ndarray:
        """Return a mono float32 waveform that resembles a gunshot transient.

        Rise time ~3 ms, decay ~60 ms, mixed sinusoids in the detector's
        target band, with a brief high-frequency crack on top.
        """
        sr = self.sample_rate

        total_ms = 80
        n = int(sr * total_ms / 1000)
        t = np.arange(n) / sr

        # Sharp attack (a few ms), exponential decay.
        attack_ms = 3.0
        attack = np.clip(t / (attack_ms / 1000.0), 0.0, 1.0)
        decay_tau = 0.020  # 20 ms decay constant
        envelope = attack * np.exp(-t / decay_tau)

        # Body of the blast: sum of a handful of sines in the target band.
        wave = np.zeros_like(t)
        for f in self.MAIN_FREQUENCIES_HZ:
            phase = float(self._rng.uniform(0, 2 * np.pi))
            wave += np.sin(2 * np.pi * f * t + phase)
        wave /= max(len(self.MAIN_FREQUENCIES_HZ), 1)

        # Crack: very short burst of wide-band noise at the onset.
        crack_len = int(sr * 0.004)  # 4 ms
        crack = self._rng.normal(0, 1.0, size=crack_len).astype(np.float64)
        crack_envelope = np.exp(-np.arange(crack_len) / (0.001 * sr))
        crack *= crack_envelope

        signal = wave * envelope
        signal[:crack_len] += 0.6 * crack * envelope[:crack_len]

        # Normalise peak to 1.0 so downstream amplitude scaling is predictable.
        peak = float(np.max(np.abs(signal)))
        if peak > 0:
            signal = signal / peak
        return signal.astype(np.float32)


def build_from_config(config_path: str) -> Tuple[GunshotSimulator, "object"]:
    """Convenience: build a simulator from a mic_positions.json config.

    Returns (simulator, system_config). system_config is the dataclass from
    config_manager.SystemConfig so callers can reuse sample_rate etc.
    """
    from config_manager import ConfigurationManager
    from tdoa_localizer import MicrophonePosition as TdoaMic

    cm = ConfigurationManager()
    cm.load_config(config_path)
    sys_cfg = cm.get_system_config()

    mic_positions = [
        TdoaMic(id=m.id, x=m.x, y=m.y, z=m.z)
        for m in cm.get_microphone_positions()
    ]
    # The config's buffer_duration is the live capture window; for one-shot
    # simulation we want a short buffer centred on the transient so the
    # correlator's Hann window doesn't attenuate it.
    sim = GunshotSimulator(
        mic_positions=mic_positions,
        sample_rate=sys_cfg.sample_rate,
        sound_speed=sys_cfg.sound_speed,
        buffer_duration=0.25,
    )
    return sim, sys_cfg
