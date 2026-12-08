"""60 s ambient score for the yoga studio film, synthesised from scratch (no samples, no licences).

64 BPM, 8 sections of two 4/4 bars (7.5 s each) so pose changes land on chord changes.
Layers: singing bowl strikes, warm detuned pad (breathing swell), soft felt-piano motif, sub drone,
air noise; convolution reverb with a synthetic stereo hall; gentle master bus.
"""
import sys, wave
import numpy as np

SR = 48000
DUR = 60.0
BEAT = 60.0 / 64
SEC = 8 * BEAT                       # 7.5 s
N = int(SR * DUR)
t_all = np.arange(N) / SR
rng = np.random.default_rng(7)

def hz(m): return 440.0 * 2 ** ((m - 69) / 12)

CHORDS = [  # MIDI voicings, one per section
    [50, 57, 61, 64, 66],            # Dmaj9
    [47, 54, 57, 61, 62],            # Bm9 (add D)
    [43, 50, 57, 59, 66],            # Gmaj9
    [45, 52, 59, 62, 64],            # Asus
    [50, 57, 61, 64, 66],            # Dmaj9
    [47, 54, 57, 61, 62],            # Bm9
    [43, 50, 57, 59, 66],            # Gmaj9
    [50, 57, 62, 64, 66, 69],        # Dmaj9 (open, final)
]
MELODY = [  # (section, beat, midi, velocity)
    (0, 4.0, 78, 0.45),
    (1, 0.0, 69, 0.55), (1, 1.5, 78, 0.6), (1, 3.0, 76, 0.5), (1, 5.0, 74, 0.55),
    (2, 0.0, 71, 0.55), (2, 1.5, 74, 0.55), (2, 3.0, 78, 0.6), (2, 5.5, 76, 0.5),
    (3, 0.0, 74, 0.55), (3, 2.0, 71, 0.5), (3, 3.0, 69, 0.5), (3, 5.0, 71, 0.45), (3, 6.5, 73, 0.4),
    (4, 0.0, 76, 0.6), (4, 1.0, 78, 0.55), (4, 2.5, 81, 0.6), (4, 4.0, 78, 0.5), (4, 6.0, 76, 0.5),
    (5, 0.0, 74, 0.55), (5, 2.0, 73, 0.5), (5, 3.5, 71, 0.5), (5, 5.0, 78, 0.55),
    (6, 0.0, 71, 0.5), (6, 1.5, 74, 0.5), (6, 3.0, 81, 0.55), (6, 5.0, 78, 0.5), (6, 6.5, 76, 0.45),
    (7, 0.0, 78, 0.5), (7, 2.0, 81, 0.45), (7, 4.0, 86, 0.35),
]
BOWLS = [(0.25, 1.0), (4 * SEC, 0.55), (7 * SEC, 0.8)]   # (time, level)

def adsr(n, a, r, sr=SR):
    e = np.ones(n); na = int(a * sr); nr = int(r * sr)
    if na: e[:na] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, na))
    if nr: e[-nr:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, nr))
    return e

def pad():
    out = np.zeros((2, N))
    over = 2.5                                   # crossfade overlap between chords
    for s, chord in enumerate(CHORDS):
        t0 = max(s * SEC - over / 2, 0.0); t1 = min((s + 1) * SEC + over / 2, DUR)
        if s == len(CHORDS) - 1: t1 = DUR
        i0, i1 = int(t0 * SR), int(t1 * SR); n = i1 - i0; t = np.arange(n) / SR
        env = adsr(n, over if s else 3.0, over if s < len(CHORDS) - 1 else 0.05)
        for m in chord:
            f0 = hz(m); lvl = (0.55 if m < 50 else 1.0) / (1 + max(0, m - 62) * 0.04)
            for ch in range(2):
                for det in (-6.0, 0.0, 6.5):
                    d = det * (1 if ch == 0 else -1) + rng.uniform(-1.5, 1.5)
                    f = f0 * 2 ** (d / 1200)
                    sig = np.zeros(n)
                    for k in range(1, 14):
                        fk = f * k
                        if fk > 9000: break
                        a = (1.0 / k) / (1 + (fk / 2200.0) ** 2)     # saw-like, warm low-pass
                        sig += a * np.sin(2 * np.pi * fk * t + rng.uniform(0, 2 * np.pi))
                    out[ch, i0:i1] += lvl * env * sig
    # breathing swell (~5.6 s cycle) and a slow fade-in at the start
    breath = 0.82 + 0.18 * np.sin(2 * np.pi * t_all / (6 * BEAT) - np.pi / 2)
    return out * breath

def shimmer():
    """A soft high string-like layer over the middle of the piece (sections 4-6): lift, then let go."""
    out = np.zeros((2, N)); t0, t1 = 4 * SEC - 1.5, 7 * SEC + 1.0
    i0, i1 = int(t0 * SR), int(t1 * SR); n = i1 - i0; t = np.arange(n) / SR
    env = np.clip(t / 4.0, 0, 1) ** 1.5 * np.clip((t1 - t0 - t) / 3.5, 0, 1)
    for s in range(4, 7):
        a0 = max(s * SEC - 1.2, t0); a1 = min((s + 1) * SEC + 1.2, t1)
        j0, j1 = int((a0 - t0) * SR), int((a1 - t0) * SR); m = j1 - j0; tt = np.arange(m) / SR
        e = adsr(m, 1.2, 1.2)
        for note in sorted(CHORDS[s])[-2:]:
            f = hz(note + 12)
            for ch in range(2):
                vib = 1 + 0.0025 * np.sin(2 * np.pi * (4.6 + 0.3 * ch) * tt + ch)
                ph = 2 * np.pi * np.cumsum(f * vib) / SR
                out[ch, i0 + j0:i0 + j1] += e * (np.sin(ph) + 0.18 * np.sin(2 * ph + 0.4))
    out[:, i0:i1] *= env; out[:, :i0] = 0; out[:, i1:] = 0
    return out

def piano():
    out = np.zeros((2, N))
    for s, b, m, v in MELODY:
        t0 = s * SEC + b * BEAT + rng.uniform(-0.012, 0.012)
        f0 = hz(m); i0 = int(t0 * SR); n = min(int(6.0 * SR), N - i0); t = np.arange(n) / SR
        sig = np.zeros(n)
        Bc = 0.00035
        for k in range(1, 12):
            fk = f0 * k * np.sqrt(1 + Bc * k * k)
            if fk > 9000: break
            a = (1 / k ** 1.1) * np.exp(-0.10 * k * (1 - v))          # softer touch -> fewer highs
            dec = 0.9 + 0.55 * k * (f0 / 440)
            for dc in (-0.6, 0.7):                                    # two strings, slight beating
                fs = fk * 2 ** (dc / 1200)
                sig += 0.5 * a * np.exp(-dec * t) * np.sin(2 * np.pi * fs * t + rng.uniform(0, 6.28))
        att = np.minimum(t / 0.006, 1.0)
        thump = np.exp(-t / 0.012) * rng.standard_normal(n) * 0.02
        thump = np.convolve(thump, np.ones(24) / 24, mode="same")
        tail = 1 - np.clip((t - 5.0) / 1.0, 0, 1)
        note = (sig * att + thump) * tail * v
        pan = np.clip((m - 74) / 14, -0.6, 0.6)
        out[0, i0:i0 + n] += note * (1 - pan) * 0.5
        out[1, i0:i0 + n] += note * (1 + pan) * 0.5
    return out

def bowl():
    out = np.zeros((2, N))
    f0 = hz(62) / 2 * 1.0                                       # D3-ish strike tone
    parts = [(1.0, 1.0, 14.0), (2.76, 0.45, 8.0), (5.40, 0.22, 4.5), (8.93, 0.10, 2.6), (13.3, 0.04, 1.4)]
    for t0, lvl in BOWLS:
        i0 = int(t0 * SR); n = min(int(16 * SR), N - i0); t = np.arange(n) / SR
        for ch in range(2):
            sig = np.zeros(n)
            for r, a, dec in parts:
                for beat in (0.0, 0.9 + 0.4 * ch):                 # split modes -> slow beating
                    sig += 0.5 * a * np.exp(-t / dec) * np.sin(2 * np.pi * (f0 * r + beat) * t + rng.uniform(0, 6.28))
            strike = np.exp(-t / 0.004) * rng.standard_normal(n) * 0.15
            strike = np.convolve(strike, np.ones(10) / 10, mode="same")
            out[ch, i0:i0 + n] += lvl * (sig * np.minimum(t / 0.003, 1) + strike)
    return out

def drone():
    f = hz(38)                                                  # D2
    env = np.clip(t_all / 6.0, 0, 1) * (1 - np.clip((t_all - 55.0) / 5.0, 0, 1))
    s = np.sin(2 * np.pi * f * t_all) + 0.25 * np.sin(2 * np.pi * 2 * f * t_all + 0.3)
    s *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.07 * t_all)
    return np.stack([s, s]) * env

def air():
    out = np.zeros((2, N))
    for ch in range(2):
        x = rng.standard_normal(N); X = np.fft.rfft(x); fr = np.fft.rfftfreq(N, 1 / SR)
        X *= np.exp(-((np.log(fr + 1) - np.log(6000)) ** 2) / 1.0)   # soft band around 6 kHz
        out[ch] = np.fft.irfft(X, N)
    out /= np.abs(out).max()
    return out * (0.6 + 0.4 * np.sin(2 * np.pi * t_all / (6 * BEAT)))

def reverb_ir(rt=(3.6, 3.0, 2.2, 1.2), length=4.5):
    n = int(length * SR); t = np.arange(n) / SR; fr = np.fft.rfftfreq(n, 1 / SR)
    edges = [(0, 300), (300, 2000), (2000, 6000), (6000, SR / 2)]
    ir = np.zeros((2, n))
    for ch in range(2):
        for (lo, hi), r in zip(edges, rt):
            x = rng.standard_normal(n); X = np.fft.rfft(x)
            X[(fr < lo) | (fr >= hi)] = 0
            ir[ch] += np.fft.irfft(X, n) * np.exp(-6.9 * t / r)
        pre = int(0.022 * SR); ir[ch] = np.concatenate([np.zeros(pre), ir[ch][:-pre]])
        ir[ch, :int(0.06 * SR)] *= np.linspace(0, 1, int(0.06 * SR))
    return ir / np.sqrt((ir ** 2).sum(axis=1, keepdims=True))

def convolve(x, h):
    n = len(x) + len(h) - 1; size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:len(x)]

def highpass(x, fc):
    X = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / np.sqrt(1 + (fc / np.maximum(fr, 1e-3)) ** 4)
    return np.fft.irfft(X, len(x))

def tilt(x, pivot=500.0, db_per_oct=3.5, lo=-6.0, hi=14.0):
    X = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / SR)
    g = np.clip(db_per_oct * np.log2(np.maximum(fr, 1.0) / pivot), lo, hi)
    return np.fft.irfft(X * 10 ** (g / 20), len(x))

def norm(x): return x / (np.sqrt((x ** 2).mean()) + 1e-12)

def main(path):
    P = norm(pad()) * 0.30
    K = piano(); K = K / np.abs(K).max() * 0.62
    B = bowl(); B = B / np.abs(B).max() * 0.50
    D = norm(drone()) * 0.045
    Sh = shimmer(); Sh = Sh / np.abs(Sh).max() * 0.07
    A = air() * 0.010
    dry = P + K + B + D + A + Sh
    ir = reverb_ir()
    wet = np.stack([convolve(dry[0], ir[0]), convolve(dry[1], ir[1])])
    mix = 0.78 * dry + 0.42 * wet
    mix = np.stack([tilt(highpass(c, 40.0)) for c in mix])
    fade = np.clip(t_all / 0.2, 0, 1) * (0.5 + 0.5 * np.cos(np.pi * np.clip((t_all - 55.5) / 4.5, 0, 1)))
    mix *= fade
    mix /= np.sqrt((mix ** 2).mean()) / 10 ** (-19 / 20)       # about -19 dBFS RMS
    mix = np.tanh(mix * 1.1) / 1.1
    peak = np.abs(mix).max()
    if peak > 0.89: mix *= 0.89 / peak
    pcm = (mix.T * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    rms = 20 * np.log10(np.sqrt((mix ** 2).mean())); print("wrote", path, "rms dB %.1f peak %.2f" % (rms, np.abs(mix).max()))

if __name__ == "__main__":
    main(sys.argv[1])
