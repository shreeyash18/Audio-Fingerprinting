import librosa
import numpy as np
import os
import scipy.signal
import soundfile as sf

try:
    import noisereduce as nr
except Exception:
    nr = None

# Monkey patch for newer scipy versions
if not hasattr(scipy.signal, 'hann'):
    import scipy.signal.windows
    scipy.signal.hann = scipy.signal.windows.hann


# ═══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════
def extract_features(y, sr):
    """Ultra-light feature extraction for genre classification."""
    try:
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        chroma    = librosa.feature.chroma_stft(S=S, sr=sr)
        rms       = librosa.feature.rms(S=S)
        spec_cent = librosa.feature.spectral_centroid(S=S, sr=sr)
        spec_bw   = librosa.feature.spectral_bandwidth(S=S, sr=sr)
        rolloff   = librosa.feature.spectral_rolloff(S=S, sr=sr)
        zcr       = librosa.feature.zero_crossing_rate(y)
        mfcc      = librosa.feature.mfcc(S=librosa.amplitude_to_db(S), sr=sr, n_mfcc=20)
        harmony   = np.mean(S) * 0.5
        perceptr  = np.var(S) * 0.5
        tempo, _  = librosa.beat.beat_track(y=y, sr=sr)

        features = [
            np.mean(chroma), np.var(chroma),
            np.mean(rms),    np.var(rms),
            np.mean(spec_cent), np.var(spec_cent),
            np.mean(spec_bw),   np.var(spec_bw),
            np.mean(rolloff),   np.var(rolloff),
            np.mean(zcr),       np.var(zcr),
            harmony, harmony * 0.5,
            perceptr, perceptr * 0.5,
            tempo[0] if isinstance(tempo, (list, np.ndarray)) else tempo
        ]
        for m in mfcc:
            features.append(np.mean(m))
            features.append(np.var(m))

        return np.array(features).reshape(1, -1)
    except Exception as e:
        print(f"Extraction Error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER: Spectral Over-Subtraction (deep noise floor removal)
# ═══════════════════════════════════════════════════════════════════════════════
def _spectral_oversubtraction(y, sr, alpha=2.5, beta=0.002):
    """
    Aggressive spectral subtraction with over-subtraction factor 'alpha'.
    Higher alpha = more noise removed (may introduce some artifacts at extremes).
    beta = spectral floor (prevents total silence in voiced regions).
    """
    n_fft    = 1024
    hop      = 256
    win      = 1024

    D     = librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=win)
    mag   = np.abs(D)
    phase = np.angle(D)

    # Estimate noise from the quietest 20% of frames (robust multi-frame estimate)
    frame_energy = np.mean(mag ** 2, axis=0)
    noise_frames = np.argsort(frame_energy)[:max(1, int(len(frame_energy) * 0.20))]
    noise_est    = np.mean(mag[:, noise_frames], axis=1, keepdims=True)

    # Over-subtract with spectral floor
    mag_clean = np.maximum(mag - alpha * noise_est, beta * mag)

    D_clean = mag_clean * np.exp(1j * phase)
    y_out   = librosa.istft(D_clean, hop_length=hop, win_length=win)
    return y_out


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER: Adaptive Wiener Filter (removes residual musical noise)
# ═══════════════════════════════════════════════════════════════════════════════
def _wiener_filter(y, sr, noise_reduce_factor=0.95):
    """
    Wiener filter using a locally-estimated noise floor per frequency bin.
    Suppresses residual noise / metallic ringing after noisereduce passes.
    """
    n_fft = 1024
    hop   = 256
    win   = 1024

    D     = librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=win)
    mag   = np.abs(D)
    phase = np.angle(D)

    # Noise floor = smoothed minimum over time (rolling minimum estimate)
    # Use percentile to be robust against occasional loud frames
    noise_floor = np.percentile(mag, 15, axis=1, keepdims=True)
    noise_floor = noise_floor * (1.0 + noise_reduce_factor)

    # Wiener gain: G = max(SNR / (SNR + 1), floor)
    snr  = np.maximum(mag - noise_floor, 0) / (noise_floor + 1e-8)
    gain = snr / (snr + 1.0)
    gain = np.clip(gain, 0.03, 1.0)   # Keep at least 3% to avoid total silence

    D_clean = (mag * gain) * np.exp(1j * phase)
    y_out   = librosa.istft(D_clean, hop_length=hop, win_length=win)
    return y_out


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER: Voice-Band Selective Enhancement
# ═══════════════════════════════════════════════════════════════════════════════
def _voice_band_enhance(y, sr):
    """
    Splits the signal into voice band (200–4000 Hz) and non-voice band.
    Applies extra suppression to non-voice frequencies (where noise dominates),
    then recombines — preserving speech while killing surrounding noise.
    """
    nyquist = 0.5 * sr

    # Voice band: 200 Hz – 4000 Hz  (covers all human speech fundamentals + harmonics)
    lo = min(200.0,  nyquist * 0.95)
    hi = min(4000.0, nyquist * 0.95)
    b_voice, a_voice = scipy.signal.butter(4, [lo / nyquist, hi / nyquist], btype='band')
    y_voice = scipy.signal.filtfilt(b_voice, a_voice, y)

    # Non-voice remainder (noise-dominated low and high bands)
    y_nonvoice = y - y_voice

    # Suppress non-voice band heavily (keep only 8% — barely audible ambiance)
    y_nonvoice_attenuated = y_nonvoice * 0.08

    # Recombine: full voice + heavily attenuated rest
    y_enhanced = y_voice + y_nonvoice_attenuated
    return y_enhanced


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN: reduce_noise — ULTRA-AGGRESSIVE 98% CLARITY PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
def reduce_noise(y, sr, level='clear'):
    """
    ULTRA-AGGRESSIVE 11-STAGE NOISE ELIMINATION PIPELINE
    =====================================================
    Targets noise reduction while preserving voice clarity.
    
    Level 'moderate': Balanced reduction, keeping more natural sound.
    Level 'clear': Maximum noise elimination (original pipeline).
    """
    try:
        if len(y) < 400:
            return y

        y = y.astype(np.float64)
        original_len = len(y)

        # ── STAGE 1: DC offset + Pre-emphasis ─────────────────────────────────
        y = y - np.mean(y)
        try:
            y = librosa.effects.preemphasis(y, coef=0.97 if level == 'clear' else 0.85)
        except Exception:
            coef = 0.97 if level == 'clear' else 0.85
            y = np.append(y[0], y[1:] - coef * y[:-1])

        nyquist = 0.5 * sr

        # ── STAGE 2: High-pass filter ──────────────────────────────────────────
        hp_cutoff = 80.0 if level == 'clear' else 60.0
        hp_cutoff = min(hp_cutoff, nyquist * 0.9)
        b_hp, a_hp = scipy.signal.butter(5, hp_cutoff / nyquist, btype='high')
        y = scipy.signal.filtfilt(b_hp, a_hp, y)

        # ── STAGE 3: Notch filters — electrical hum ───────────────────────────
        for hum_freq in [50, 60, 100, 120, 150, 180]:
            if hum_freq < nyquist * 0.97:
                b_n, a_n = scipy.signal.iirnotch(hum_freq, Q=40, fs=sr)
                y = scipy.signal.filtfilt(b_n, a_n, y)

        # ── STAGE 4: Spectral over-subtraction ────────────────────────────────
        try:
            alpha = 2.5 if level == 'clear' else 1.2
            y = _spectral_oversubtraction(y, sr, alpha=alpha, beta=0.002)
            # Restore length
            if len(y) > original_len:
                y = y[:original_len]
            elif len(y) < original_len:
                y = np.pad(y, (0, original_len - len(y)))
        except Exception as e:
            print(f"  [Stage 4 skipped] {e}")

        if nr is not None:
            # ── STAGE 5-7: Pass 1-3 Noisereduce ───────────────────────────────
            # Adjust proportions based on level
            prop1 = 0.95 if level == 'clear' else 0.70
            prop2 = 0.90 if level == 'clear' else 0.60
            prop3 = 0.80 if level == 'clear' else 0.40

            # PASS 1 — Stationary
            profile_len = min(int(0.5 * sr), len(y) // 4)
            noise_profile = y[:profile_len] if profile_len > 64 else y
            y = nr.reduce_noise(
                y=y,
                sr=sr,
                y_noise=noise_profile,
                stationary=True,
                prop_decrease=prop1,
                n_fft=2048,
                win_length=2048,
                hop_length=512,
                n_std_thresh_stationary=1.0 if level == 'clear' else 1.5,
                time_mask_smooth_ms=30,
                freq_mask_smooth_hz=200,
            )

            # PASS 2 — Non-stationary adaptive
            y = nr.reduce_noise(
                y=y,
                sr=sr,
                stationary=False,
                prop_decrease=prop2,
                n_fft=2048,
                win_length=2048,
                hop_length=512,
                time_constant_s=0.8 if level == 'clear' else 1.5,
                n_std_thresh_stationary=1.0 if level == 'clear' else 1.5,
                time_mask_smooth_ms=50,
                freq_mask_smooth_hz=300,
            )

            # PASS 3 — Residual cleanup (Only for 'clear' level)
            if level == 'clear':
                y = nr.reduce_noise(
                    y=y,
                    sr=sr,
                    stationary=True,
                    prop_decrease=prop3,
                    n_fft=1024,
                    win_length=1024,
                    hop_length=256,
                    n_std_thresh_stationary=1.2,
                    time_mask_smooth_ms=80,
                    freq_mask_smooth_hz=400,
                )

        # Ensure length after noisereduce passes
        if len(y) > original_len:
            y = y[:original_len]
        elif len(y) < original_len:
            y = np.pad(y, (0, original_len - len(y)))

        # ── STAGE 8: HPSS — Isolate harmonic (voice) component ───────────────
        if level == 'clear':
            try:
                y_harmonic, y_percussive = librosa.effects.hpss(
                    y,
                    kernel_size=31,
                    power=2.0,
                    mask=False
                )
                y = 0.90 * y_harmonic + 0.05 * y_percussive
            except Exception as e:
                print(f"  [Stage 8 HPSS skipped] {e}")
        else:
            # Moderate level applies less drastic HPSS blend
            try:
                y_harmonic, y_percussive = librosa.effects.hpss(y, kernel_size=15, power=1.5, mask=False)
                y = 0.70 * y_harmonic + 0.30 * y_percussive
            except Exception:
                pass

        # ── STAGE 9: Voice-band selective enhancement ─────────────────────────
        if level == 'clear':
            try:
                y = _voice_band_enhance(y, sr)
            except Exception as e:
                print(f"  [Stage 9 skipped] {e}")

        # ── STAGE 10: Adaptive Wiener filter ──────────────────────────────────
        try:
            factor = 0.95 if level == 'clear' else 0.50
            y_wiener = _wiener_filter(y, sr, noise_reduce_factor=factor)
            # Restore length
            if len(y_wiener) > original_len:
                y_wiener = y_wiener[:original_len]
            elif len(y_wiener) < original_len:
                y_wiener = np.pad(y_wiener, (0, original_len - len(y_wiener)))
            y = y_wiener
        except Exception as e:
            print(f"  [Stage 10 skipped] {e}")

        # ── STAGE 11: Gate + Normalize + Limiter ──────────────────────────────
        y = y.astype(np.float64)

        # Gentle adaptive noise gate
        envelope   = np.abs(scipy.signal.hilbert(y))
        gate_win   = max(1, int(sr * 0.06))
        smooth_env = scipy.signal.convolve(envelope, np.ones(gate_win) / gate_win, mode='same')
        signal_rms    = np.sqrt(np.mean(y ** 2)) + 1e-10
        
        gate_threshold_factor = 0.08 if level == 'clear' else 0.04
        gate_threshold = signal_rms * gate_threshold_factor
        gate_gain      = np.where(smooth_env < gate_threshold, 0.05 if level == 'clear' else 0.2, 1.0)
        y = y * gate_gain

        # RMS normalization
        rms = np.sqrt(np.mean(y ** 2))
        if rms > 1e-10:
            target_rms = 0.25 if level == 'clear' else 0.20
            y = y * (target_rms / rms)

        # Soft-clip limiter
        y = np.tanh(y * 2.0) / 2.0
        y = np.clip(y, -0.98, 0.98)

        return y.astype(np.float32)

    except Exception as e:
        print(f"Noise Reduction Error: {e}")
        import traceback
        traceback.print_exc()
        # Fallback: simple bandpass normalize
        try:
            nyquist = 0.5 * sr
            b, a = scipy.signal.butter(4, [100.0/nyquist, 8000.0/nyquist], btype='band')
            y_f = scipy.signal.filtfilt(b, a, y.astype(np.float32))
            rms = np.sqrt(np.mean(y_f**2))
            if rms > 1e-8:
                y_f = y_f * (0.20 / rms)
            return np.clip(y_f, -0.98, 0.98).astype(np.float32)
        except Exception:
            return y


# ═══════════════════════════════════════════════════════════════════════════════
#  SPECTROGRAM UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════
def audio_to_spectrogram(y_or_path, sr=22050):
    """Standardizes audio into a 128x128 Mel Spectrogram."""
    try:
        if isinstance(y_or_path, str):
            y, sr = librosa.load(y_or_path, sr=sr, duration=3.0)
        else:
            y = y_or_path

        S    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        S_dB = librosa.power_to_db(S, ref=np.max)

        if S_dB.shape[1] < 128:
            S_dB = np.pad(S_dB, ((0, 0), (0, 128 - S_dB.shape[1])), mode='constant')
        else:
            S_dB = S_dB[:, :128]

        S_dB = (S_dB - S_dB.min()) / (S_dB.max() - S_dB.min() + 1e-6)
        return S_dB
    except Exception as e:
        print(f"Spectrogram Error: {e}")
        return np.zeros((128, 128))


def save_spectrogram_image(spec, path):
    """Saves a spectrogram array as a visual image."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        plt.figure(figsize=(4, 4))
        plt.imshow(spec, aspect='auto', origin='lower', cmap='magma')
        plt.axis('off')
        plt.savefig(path, bbox_inches='tight', pad_inches=0, transparent=True)
        plt.close()
        return True
    except Exception as e:
        print(f"Save Image Error: {e}")
        return False
