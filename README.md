# Gunshot Localization System

Real-time acoustic gunshot detection and localization using an 8-microphone
array and Time-Difference-of-Arrival (TDoA) multilateration. The system
captures synchronised multi-channel audio, detects the muzzle-blast
transient, computes sub-sample TDoAs via cross-correlation, and solves a
weighted least-squares multilateration to report a 3-D source position in
under 100 ms end-to-end.

**Built by Sai Harshavardhan** ·
[GitHub](https://github.com/HarshaVardhan3002/GunShot_Detection)

---

## Try the live demo (no hardware required)

Most reviewers will not have an 8-channel audio interface on their desk, so
the project ships a fully self-contained **web demo** that synthesises
multi-channel audio on the fly and runs the real detection + localization
pipeline on it.

```bash
git clone https://github.com/HarshaVardhan3002/GunShot_Detection.git
cd GunShot_Detection
pip install -r requirements.txt
python web_app.py
# open http://127.0.0.1:5000
```

Click anywhere on the map to fire a simulated gunshot. You will see:

- 8 microphones laid out on a 10 m × 10 m grid
- Animated TDoA rings expanding from the shot position at the speed of sound
- The predicted source (green) overlaid on the true source (orange)
- Detector / localizer confidence and end-to-end latency
- A rolling log of recent shots

Typical accuracy at 35 dB SNR: **sub-centimetre** position error with
**≈ 50 ms** end-to-end latency.

## Also runnable from the terminal

```bash
# One-shot simulation at a specific source position
python main.py --simulate --source 7.5 2.3 --snr-db 35

# A batch of 10 randomised shots with JSON output
python main.py --simulate --runs 10 --json
```

## What is actually happening

1. **`simulator.py`** synthesises a mono muzzle-blast waveform
   (sharp attack, exponential decay, energy in the 250 Hz – 2.4 kHz band
   plus a 4 ms wideband crack) and renders it onto each of the eight
   microphones with the correct propagation delay (`distance / c`), 1/r
   attenuation, and per-channel Gaussian noise at a configurable SNR.
2. **`gunshot_detector.AmplitudeBasedDetector`** runs amplitude + frequency
   analysis per channel, adaptively tracks the noise floor, and fuses
   results across channels into a (detected, confidence, metadata) tuple.
3. **`tdoa_localizer.CrossCorrelationTDoALocalizer`** band-pass-filters
   each channel, computes FFT-based cross-correlation for every microphone
   pair (28 pairs for 8 mics), parabolically interpolates the correlation
   peak for sub-sample precision, and builds a signed TDoA matrix in the
   convention `tdoa[i, j] = (d_j − d_i) / c`.
4. **Multilateration** uses `scipy.optimize.least_squares` with multiple
   initial guesses and relaxed fallbacks, weighted by per-pair correlation
   quality. Failed physical-plausibility checks (e.g. geometry, residual
   thresholds) are rejected and reported rather than returning a bogus
   position.

## Project layout

```
GunShot_Detection/
├── README.md
├── requirements.txt
├── main.py                       # CLI entry point (simulate / live)
├── web_app.py                    # Flask web demo server
├── simulator.py                  # Synthetic multi-channel gunshot generator
├── static/
│   └── index.html                # Single-page recruiter-facing UI
├── config/
│   └── mic_positions.json        # 8-microphone array geometry + system params
├── audio_capture.py              # Live sounddevice capture (optional)
├── gunshot_detector.py           # Amplitude + frequency detector
├── tdoa_localizer.py             # Cross-correlation TDoA + multilateration
├── intensity_filter.py           # Per-channel SNR weighting
├── adaptive_channel_selector.py  # Dynamic channel selection under noise
├── main_pipeline.py              # Live streaming pipeline orchestration
├── output_formatter.py           # Console / JSON / CSV formatters
├── structured_logger.py          # Structured logging and metrics
├── error_handler.py              # Error taxonomy and recovery
├── diagnostics.py                # Self-test and health checks
├── config_manager.py             # JSON config loader + validation
├── utils.py                      # Small helpers
└── tests/                        # 20+ unit / integration tests
```

## Real hardware mode

For deployments with an 8-channel audio interface:

```bash
python main.py --live --mic_config config/mic_positions.json
```

Recommended hardware: Focusrite Scarlett 18i20 or PreSonus Studio 1824c
with phantom-powered condenser mics (AT2020, Rode NT1). Mic positions in
metres go into `config/mic_positions.json`; the rest is automatic.

## Configuration

```json
{
  "microphones": [
    { "id": 1, "x": 0.0,  "y": 0.0,  "z": 0.0 },
    { "id": 2, "x": 10.0, "y": 0.0,  "z": 0.0 },
    ...
  ],
  "system": {
    "sample_rate": 48000,
    "sound_speed": 343.0,
    "detection_threshold_db": -20.0,
    "buffer_duration": 2.0,
    "min_confidence": 0.7
  }
}
```

## Performance

| Metric | Typical |
| --- | --- |
| Detection latency (8 ch, 0.25 s buffer) | ~ 8 ms |
| Localization latency (28 mic pairs) | ~ 35 ms |
| End-to-end latency | **< 50 ms** |
| Position error (SNR ≥ 35 dB) | **< 5 cm** |
| Position error (SNR 20 dB) | < 1 m |
| Memory footprint | < 100 MB |

Measured on an Intel i7 laptop, single thread, simulated inputs.

## Tests

```bash
pip install pytest
pytest tests/test_tdoa_localizer.py         # 22 pass
pytest tests/                                # full suite
```

## Notable engineering notes

- **Sign-convention bug fix in the TDoA correlator.** The original
  cross-correlation returned a delay with the wrong sign relative to the
  convention the multilateration solver expected, which caused every
  predicted source to be mirrored across the array centre. The fix lives
  in `tdoa_localizer._cross_correlate_signals` (and the test that locked
  in the wrong behaviour was updated to match the solver's convention).
- **Simulator calibration.** The simulation buffer is intentionally short
  (0.25 s) and the shot is placed near the start so the correlator's Hann
  preprocessing window does not attenuate the transient. Buffer duration
  for live capture is unaffected.
- **Cooldown bypass in demo mode.** The detector has a real-time cooldown
  to suppress rapid-fire double-counts. The simulator and web demo reset
  it per shot so every click produces a fresh evaluation.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

Signal processing built on `scipy.signal`, multilateration on
`scipy.optimize.least_squares`, web UI on Flask + plain HTML/JS/Canvas.

---

> *This system is intended for security, research, and public-safety
> monitoring use cases. Ensure compliance with local laws on audio
> recording and surveillance before any live deployment.*
