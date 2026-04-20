import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis as scipy_kurtosis, skew as scipy_skew, anderson


def compute_energy(iq: np.ndarray) -> float:
    return float(np.mean(np.abs(iq) ** 2))


def compute_psd(iq: np.ndarray, fs: float = 100e6):
    freqs, psd = welch(iq, fs=fs, nperseg=1024, return_onesided=False)
    return freqs, psd


def spectral_flatness(psd: np.ndarray) -> float:
    psd = psd + 1e-12
    geometric_mean = np.exp(np.mean(np.log(psd)))
    arithmetic_mean = np.mean(psd)
    return float(geometric_mean / arithmetic_mean)


# -------------------- NEW FEATURES --------------------

def peak_to_mean_psd_ratio(psd: np.ndarray) -> float:
    """max(PSD) / mean(PSD). Narrowband signals create spectral peaks."""
    mean_val = np.mean(psd)
    if mean_val < 1e-20:
        return 0.0
    return float(np.max(psd) / mean_val)


def amplitude_kurtosis(iq: np.ndarray) -> float:
    """
    Kurtosis of the amplitude envelope.
    Gaussian noise has excess kurtosis ~0.
    Modulated signals (OFDM) have a different amplitude distribution.
    """
    amplitude = np.abs(iq)
    return float(scipy_kurtosis(amplitude, fisher=True))


def _compute_acf(iq: np.ndarray) -> np.ndarray:
    """Compute FFT-based autocorrelation on 25% subsample (5x faster)."""
    n = len(iq)
    acf_n = n // 4
    iq_sub = iq[:acf_n]
    fft_size = 1
    while fft_size < 2 * acf_n:
        fft_size *= 2
    IQ_fft = np.fft.fft(iq_sub, n=fft_size)
    acf = np.fft.ifft(IQ_fft * np.conj(IQ_fft)).real[:acf_n]
    return acf


def autocorrelation_peak(iq: np.ndarray, fs: float = 100e6,
                         acf: np.ndarray = None) -> float:
    """
    Peak-to-DC ratio of the cyclic autocorrelation at OFDM symbol lags.
    Uses FFT-based autocorrelation: O(n log n) instead of brute-force O(n * n_lags).
    """
    n = len(iq)
    candidate_lags = [1024, 2048, 4096, 8192]
    search_window = 64

    if acf is None:
        acf = _compute_acf(iq)

    autocorr_dc = acf[0]
    if autocorr_dc < 1e-20:
        return 0.0

    best_ratio = 0.0

    for lag_center in candidate_lags:
        if lag_center + search_window >= n:
            continue
        lag_start = max(0, lag_center - search_window)
        lag_end = min(n, lag_center + search_window)
        lags = np.arange(lag_start, lag_end)
        # Normalize by (n - lag) to match unbiased autocorrelation
        peak_val = float(np.max(np.abs(acf[lag_start:lag_end]) / (n - lags)))
        ratio = peak_val / (autocorr_dc / n)
        if ratio > best_ratio:
            best_ratio = ratio

    return float(best_ratio)


def subband_energy_variance(iq: np.ndarray, fs: float = 100e6,
                            n_subbands: int = 16) -> float:
    """
    Divide the spectrum into n_subbands equal bands and compute the
    variance of the normalised per-band energy.
    Signals concentrate energy in specific sub-bands; noise is uniform.
    """
    _, psd = welch(iq, fs=fs, nperseg=1024, return_onesided=False)
    n_bins = len(psd)
    band_size = n_bins // n_subbands

    band_energies = np.array([
        float(np.sum(psd[i * band_size:(i + 1) * band_size]))
        for i in range(n_subbands)
    ])

    total = np.sum(band_energies)
    if total < 1e-20:
        return 0.0
    band_energies_norm = band_energies / total
    return float(np.var(band_energies_norm))


def spectral_entropy(psd: np.ndarray) -> float:
    """
    Shannon entropy of the normalised PSD (treated as a probability
    distribution).  Noise has high entropy (flat PSD); signals have
    lower entropy (concentrated energy).
    """
    psd_safe = psd + 1e-12
    p = psd_safe / np.sum(psd_safe)
    return float(-np.sum(p * np.log2(p)))


def papr(iq: np.ndarray) -> float:
    """
    Peak-to-Average Power Ratio in dB.
    OFDM signals have high PAPR (~8-12 dB); Gaussian noise ~5 dB.
    """
    power = np.abs(iq) ** 2
    avg_power = np.mean(power)
    if avg_power < 1e-20:
        return 0.0
    return float(10.0 * np.log10(np.max(power) / avg_power))


def psd_kurtosis(psd: np.ndarray) -> float:
    """
    Kurtosis of the PSD vector itself (not the IQ amplitude).
    Narrowband signals produce heavy-tailed PSD distributions
    (a few bins have very high power).
    """
    val = scipy_kurtosis(psd, fisher=True)
    if not np.isfinite(val):
        return 0.0
    return float(val)


def subband_energy_max_ratio(iq: np.ndarray, fs: float = 100e6,
                             n_subbands: int = 16) -> float:
    """
    max(subband_energy) / min(subband_energy).
    Signals create large ratios (energy concentrated); noise ≈ 1.
    """
    _, psd = welch(iq, fs=fs, nperseg=1024, return_onesided=False)
    n_bins = len(psd)
    band_size = n_bins // n_subbands

    band_energies = np.array([
        float(np.sum(psd[i * band_size:(i + 1) * band_size]))
        for i in range(n_subbands)
    ])

    min_e = np.min(band_energies)
    if min_e < 1e-20:
        return 0.0
    return float(np.max(band_energies) / min_e)


# -------------------- ROUND-3 FEATURES --------------------

def bandwidth_occupancy(psd: np.ndarray, threshold_db: float = 6.0) -> float:
    """
    Fraction of spectral bins that are >threshold_db above the median.
    Signals occupy a portion of the band; noise occupies none.
    Returns value in [0, 1].
    """
    psd_db = 10.0 * np.log10(psd + 1e-12)
    median_db = np.median(psd_db)
    occupied = np.sum(psd_db > (median_db + threshold_db))
    return float(occupied / len(psd))


def spectral_rolloff(psd: np.ndarray, percentile: float = 0.85) -> float:
    """
    Fraction of bins needed to contain `percentile` of total spectral energy.
    Signals concentrate energy → low rolloff; noise spreads → high rolloff.
    """
    cum_energy = np.cumsum(np.sort(psd)[::-1])
    total = cum_energy[-1]
    if total < 1e-20:
        return 1.0
    idx = np.searchsorted(cum_energy, percentile * total)
    return float((idx + 1) / len(psd))


def psd_skewness(psd: np.ndarray) -> float:
    """Skewness of PSD distribution — signals create asymmetric (right-skewed) PSD."""
    return float(scipy_skew(psd))


def amplitude_std(iq: np.ndarray) -> float:
    """Standard deviation of the amplitude envelope.
    Signals have structured amplitude variation; noise is more uniform."""
    return float(np.std(np.abs(iq)))


def phase_std(iq: np.ndarray) -> float:
    """Standard deviation of the instantaneous phase differences (unwrapped).
    Modulated signals have structured phase; noise has random phase."""
    phase = np.angle(iq)
    phase_diff = np.diff(phase)
    # Wrap to [-pi, pi]
    phase_diff = np.arctan2(np.sin(phase_diff), np.cos(phase_diff))
    return float(np.std(phase_diff))


def spectral_centroid(psd: np.ndarray) -> float:
    """
    Normalized spectral centroid (0 = DC, 1 = Nyquist).
    Measures where the 'center of mass' of the spectrum is.
    """
    total = np.sum(psd)
    if total < 1e-20:
        return 0.5
    bins = np.arange(len(psd))
    centroid = np.sum(bins * psd) / total
    return float(centroid / len(psd))


def spectral_bandwidth(psd: np.ndarray) -> float:
    """
    Normalized spectral bandwidth (spread around centroid).
    Narrowband signals have small bandwidth; wideband/noise have large.
    """
    total = np.sum(psd)
    if total < 1e-20:
        return 0.0
    bins = np.arange(len(psd))
    centroid = np.sum(bins * psd) / total
    bw = np.sqrt(np.sum(((bins - centroid) ** 2) * psd) / total)
    return float(bw / len(psd))


def zero_crossing_rate(iq: np.ndarray) -> float:
    """
    Zero-crossing rate of the real part of the IQ signal.
    Related to dominant frequency. Signals vs noise have different rates.
    """
    real = iq.real if np.iscomplexobj(iq) else iq
    signs = np.sign(real)
    crossings = np.sum(np.abs(np.diff(signs)) > 0)
    return float(crossings / len(real))


def crest_factor(iq: np.ndarray) -> float:
    """Peak / RMS ratio. Different signal types have characteristic crest factors."""
    amp = np.abs(iq)
    rms = np.sqrt(np.mean(amp ** 2))
    if rms < 1e-20:
        return 0.0
    return float(np.max(amp) / rms)


def spectral_edge_density(psd: np.ndarray, low_frac: float = 0.1,
                          high_frac: float = 0.9) -> float:
    """
    Ratio of energy in the spectral edges vs. the center.
    Helps detect signals offset from center frequency.
    """
    n = len(psd)
    low_idx = int(n * low_frac)
    high_idx = int(n * high_frac)
    edge_energy = np.sum(psd[:low_idx]) + np.sum(psd[high_idx:])
    center_energy = np.sum(psd[low_idx:high_idx])
    total = edge_energy + center_energy
    if total < 1e-20:
        return 0.0
    return float(edge_energy / total)


# -------------------- ROUND-4 FEATURES (hard-sample rescue) --------------------

def energy_normalized_coherence(iq: np.ndarray, fs: float = 100e6,
                                 acf: np.ndarray = None) -> float:
    """
    autocorrelation_peak / sqrt(energy).
    Weak signals maintain temporal coherence despite low energy.
    This separates 'weak but coherent signals' from 'weak random noise'.
    """
    energy = compute_energy(iq)
    denom = max(np.sqrt(energy), 1e-10)
    ac_peak = autocorrelation_peak(iq, fs=fs, acf=acf)
    return float(ac_peak / denom)


def spectral_peak_sharpness(psd: np.ndarray) -> float:
    """
    max(PSD) / percentile_75(PSD).
    More robust than peak_to_mean_ratio — rejects sporadic noise spikes
    that inflate the mean. Real signals have sustained peaks; noise has
    occasional glitches.
    """
    p75 = np.percentile(psd, 75)
    if p75 < 1e-20:
        return 0.0
    return float(np.max(psd) / p75)


def temporal_energy_variance(iq: np.ndarray, n_chunks: int = 16) -> float:
    """
    Divide signal into n_chunks time segments, compute energy per chunk,
    return variance of normalized chunk energies.
    Real signals have consistent energy over time; noise with sporadic
    bursts has high temporal variance.
    """
    chunk_size = len(iq) // n_chunks
    chunk_energies = np.array([
        float(np.mean(np.abs(iq[i * chunk_size:(i + 1) * chunk_size]) ** 2))
        for i in range(n_chunks)
    ])
    total = np.sum(chunk_energies)
    if total < 1e-20:
        return 0.0
    normed = chunk_energies / total
    return float(np.var(normed))


def psd_iqr(psd: np.ndarray) -> float:
    """
    Interquartile range of PSD values.
    More robust spread measure than kurtosis — immune to the inverted
    kurtosis problem seen in ultra-low-SNR signal samples.
    """
    return float(np.percentile(psd, 75) - np.percentile(psd, 25))


def subband_spectral_flatness_std(iq: np.ndarray, fs: float = 100e6,
                                   n_subbands: int = 4) -> float:
    """
    Compute spectral flatness for each of n_subbands frequency subbands,
    return std across subbands.
    Signals create non-flat spectra in specific subbands; noise is flat
    everywhere → low std.
    """
    _, psd = welch(iq, fs=fs, nperseg=1024, return_onesided=False)
    n_bins = len(psd)
    band_size = n_bins // n_subbands

    flatness_values = []
    for i in range(n_subbands):
        sub_psd = psd[i * band_size:(i + 1) * band_size]
        sub_psd = sub_psd + 1e-12
        gm = np.exp(np.mean(np.log(sub_psd)))
        am = np.mean(sub_psd)
        flatness_values.append(gm / am)

    return float(np.std(flatness_values))


def cyclic_autocorrelation_score(iq: np.ndarray, acf: np.ndarray = None) -> float:
    """
    FFT of the autocorrelation magnitude — looks for periodic peaks
    at OFDM symbol rates.
    This is the gold-standard technique for detecting OFDM signals at
    low SNR. Even when the signal is buried in noise, the cyclic prefix
    creates periodic autocorrelation structure that survives.
    """
    n = len(iq)
    if acf is None:
        acf = _compute_acf(iq)

    # Use first quarter of ACF to focus on short-lag periodicities
    acf_segment = np.abs(acf[:n // 4])

    # FFT of ACF magnitude to find periodic peaks
    acf_fft = np.abs(np.fft.fft(acf_segment))

    # Normalize: peak / mean (excluding DC)
    acf_fft_no_dc = acf_fft[1:len(acf_fft) // 2]
    mean_val = np.mean(acf_fft_no_dc)
    if mean_val < 1e-20:
        return 0.0
    return float(np.max(acf_fft_no_dc) / mean_val)


# -------------------- Round-5 features (spectrum sensing) --------------------

def eigenvalue_ratio_mme(iq: np.ndarray, window_size: int = 128) -> float:
    """
    Maximum-Minimum Eigenvalue (MME) ratio detector.
    Gold standard for spectrum sensing. Under noise: ~1. Under signal: >> 1.
    """
    n = len(iq)
    n_windows = n // window_size
    iq_matrix = iq[:n_windows * window_size].reshape(n_windows, window_size)
    cov = np.dot(iq_matrix.T.conj(), iq_matrix) / n_windows
    eigenvalues = np.abs(np.linalg.eigvalsh(cov))
    lam_min = np.min(eigenvalues)
    if lam_min < 1e-20:
        return 0.0
    return float(np.max(eigenvalues) / lam_min)


def anderson_darling_stat(iq: np.ndarray, subsample: int = 100000) -> float:
    """
    Anderson-Darling test of |IQ|^2 against exponential distribution.
    Under pure noise (Rayleigh amplitude), |IQ|^2 is exponential.
    Signals break this -> higher test statistic.
    """
    amp_sq = np.abs(iq[:subsample]) ** 2
    mean_val = np.mean(amp_sq)
    if mean_val < 1e-20:
        return 0.0
    amp_sq = amp_sq / mean_val
    result = anderson(amp_sq, 'expon')
    return float(result.statistic)


def spectral_kurtosis_max(iq: np.ndarray, n_segments: int = 256,
                          fft_size: int = 1024) -> float:
    """
    Per-frequency kurtosis across time segments. Return max over all bins.
    Signals create non-Gaussian statistics at specific frequencies.
    """
    n = len(iq)
    step = n // n_segments
    powers = np.zeros((n_segments, fft_size))
    for i in range(n_segments):
        start = i * step
        seg = iq[start:start + fft_size]
        powers[i] = np.abs(np.fft.fft(seg)) ** 2
    sk = scipy_kurtosis(powers, axis=0, fisher=True)
    return float(np.max(sk))


def eigenvalue_ratio_mme_large(iq: np.ndarray, window_size: int = 1024) -> float:
    """MME at larger window — catches narrowband signals invisible at ws=128."""
    n = len(iq)
    n_windows = n // window_size
    iq_matrix = iq[:n_windows * window_size].reshape(n_windows, window_size)
    cov = np.dot(iq_matrix.T.conj(), iq_matrix) / n_windows
    eigenvalues = np.abs(np.linalg.eigvalsh(cov))
    lam_min = np.min(eigenvalues)
    if lam_min < 1e-20:
        return 0.0
    return float(np.max(eigenvalues) / lam_min)


def eigenvalue_ratio_mme_mid(iq: np.ndarray, window_size: int = 512) -> float:
    """MME at mid window size — intermediate resolution."""
    n = len(iq)
    n_windows = n // window_size
    iq_matrix = iq[:n_windows * window_size].reshape(n_windows, window_size)
    cov = np.dot(iq_matrix.T.conj(), iq_matrix) / n_windows
    eigenvalues = np.abs(np.linalg.eigvalsh(cov))
    lam_min = np.min(eigenvalues)
    if lam_min < 1e-20:
        return 0.0
    return float(np.max(eigenvalues) / lam_min)


def cyclic_autocorrelation_log(iq: np.ndarray, acf=None) -> float:
    """Log of cyclic autocorrelation score — linearizes gap for tree-based models."""
    if acf is None:
        acf = _compute_acf(iq)
    n = len(iq)
    acf_segment = np.abs(acf[:n // 4])
    acf_fft = np.abs(np.fft.fft(acf_segment))
    acf_fft_no_dc = acf_fft[1:len(acf_fft) // 2]
    mean_val = np.mean(acf_fft_no_dc)
    if mean_val < 1e-20:
        return 0.0
    score = np.max(acf_fft_no_dc) / mean_val
    return float(np.log1p(score))


# -------------------- Round-9: Phase & ACF structure --------------------

def phase_coherence(iq: np.ndarray) -> float:
    """Circular coherence of instantaneous phase differences.
    Returns resultant length: 0 = random phases, 1 = perfectly coherent.
    Replaces broken phase_std which used linear std on circular data."""
    phase_diff = np.diff(np.angle(iq))
    phase_diff = np.arctan2(np.sin(phase_diff), np.cos(phase_diff))
    resultant = np.abs(np.mean(np.exp(1j * phase_diff)))
    return float(resultant)


def energy_periodicity_ratio(iq: np.ndarray, acf: np.ndarray) -> float:
    """log(cyclic_score) / log(energy). High for weak-but-periodic signals.
    Directly captures the hard FN contradiction: low energy + high periodicity."""
    energy = np.mean(np.abs(iq) ** 2)
    n = len(iq)
    acf_segment = np.abs(acf[:n // 4])
    acf_fft = np.abs(np.fft.fft(acf_segment))
    acf_fft_no_dc = acf_fft[1:len(acf_fft) // 2]
    mean_val = np.mean(acf_fft_no_dc)
    if mean_val < 1e-20:
        return 0.0
    cyclic = np.max(acf_fft_no_dc) / mean_val
    return float(np.log1p(cyclic) / (np.log1p(energy) + 1e-10))


def acf_peak_sharpness(acf: np.ndarray) -> float:
    """Sharpness of strongest ACF peak. Sharp peaks indicate signal periodicity.
    Signals have narrow, sharp ACF peaks; noise has broad, flat ACF."""
    n = len(acf)
    quarter = n // 4
    acf_norm = np.abs(acf[:quarter]) / (np.abs(acf[0]) + 1e-20)
    peak_idx = np.argmax(acf_norm[1:]) + 1
    peak_val = acf_norm[peak_idx]
    above_half = np.sum(acf_norm[1:quarter] > peak_val * 0.5)
    return float(peak_val / (above_half + 1))


def acf_decay_rate(acf: np.ndarray) -> float:
    """Ratio of near-lag to far-lag ACF energy. Fast decay (noise) = high ratio.
    Signals maintain correlation longer → slower decay → ratio closer to 1."""
    n = len(acf)
    acf_norm = np.abs(acf) / (np.abs(acf[0]) + 1e-20)
    n1 = max(1, n // 100)
    n10 = max(1, n // 10)
    e1 = np.mean(acf_norm[:n1])
    e10 = np.mean(acf_norm[:n10])
    return float(e1 / (e10 + 1e-10))


def phase_entropy_feature(iq: np.ndarray, n_bins: int = 32,
                          subsample: int = 500000) -> float:
    """Shannon entropy of phase histogram. Noise = max entropy (uniform phase),
    narrowband signal = lower entropy (concentrated phase distribution)."""
    phase = np.angle(iq[:subsample])
    hist, _ = np.histogram(phase, bins=n_bins, range=(-np.pi, np.pi))
    p = (hist + 1) / (len(phase) + n_bins)  # Laplace smoothing
    return float(-np.sum(p * np.log2(p)))


# -------------------- Round-7: Hi-res PSD (nperseg=4096) --------------------

def hires_spectral_flatness(psd_4k: np.ndarray) -> float:
    """Spectral flatness at 24.4 kHz resolution — resolves narrowband signals."""
    p = psd_4k + 1e-12
    return float(np.exp(np.mean(np.log(p))) / np.mean(p))


def hires_peak_to_mean_ratio(psd_4k: np.ndarray) -> float:
    """Peak-to-mean on fine-resolution PSD — narrow peaks are taller."""
    m = np.mean(psd_4k)
    return float(np.max(psd_4k) / m) if m > 1e-20 else 0.0


def hires_psd_skewness(psd_4k: np.ndarray) -> float:
    """Skewness of 4096-bin PSD — narrowband signals create right skew."""
    return float(scipy_skew(psd_4k))


def hires_spectral_entropy(psd_4k: np.ndarray) -> float:
    """Shannon entropy on 4096-bin PSD — finer resolution lowers entropy for signals."""
    p = (psd_4k + 1e-12) / np.sum(psd_4k + 1e-12)
    return float(-np.sum(p * np.log2(p)))


def hires_subband_energy_variance(psd_4k: np.ndarray, n_subbands: int = 16) -> float:
    """Variance of energy across 16 subbands of the 4096-bin PSD."""
    band_size = len(psd_4k) // n_subbands
    band_e = np.array([np.sum(psd_4k[i * band_size:(i + 1) * band_size])
                       for i in range(n_subbands)])
    total = np.sum(band_e)
    if total < 1e-20:
        return 0.0
    return float(np.var(band_e / total))


# -------------------- Round-8: PSD similarity (lightweight) --------------------

def psd_similarity_features(iq: np.ndarray, fs: float = 100e6,
                            n_chunks: int = 8) -> dict:
    """
    PSD cosine similarity between adjacent chunks.
    Uses FFT periodogram (no scipy.signal.welch) to avoid sandbox fork issues.
    """
    n = len(iq)
    chunk_size = n // n_chunks
    fft_bins = 1024
    chunk_psds = np.zeros((n_chunks, fft_bins))

    for ci in range(n_chunks):
        chunk = iq[ci * chunk_size:(ci + 1) * chunk_size]
        n_sub = len(chunk) // fft_bins
        psd_acc = np.zeros(fft_bins)
        for si in range(n_sub):
            seg = chunk[si * fft_bins:(si + 1) * fft_bins]
            psd_acc += np.abs(np.fft.fft(seg)) ** 2
        chunk_psds[ci] = psd_acc / n_sub

    # Cosine similarity between adjacent chunk PSDs
    n_pairs = n_chunks - 1
    adj_psd_sim = np.zeros(n_pairs)
    for ci in range(n_pairs):
        p_i = chunk_psds[ci]
        p_j = chunk_psds[ci + 1]
        psd_dot = np.dot(p_i, p_j)
        psd_denom = np.linalg.norm(p_i) * np.linalg.norm(p_j)
        adj_psd_sim[ci] = psd_dot / psd_denom if psd_denom > 1e-20 else 0.0

    return {
        "psd_similarity_mean": float(np.mean(adj_psd_sim)),
        "psd_similarity_min": float(np.min(adj_psd_sim)),
    }


# -------------------- MAIN FUNCTION --------------------

def extract_features(iq: np.ndarray, fs: float = 100e6) -> dict:
    """
    Full feature vector: 65 features across 9 rounds.
    """
    energy = compute_energy(iq)
    _, psd = compute_psd(iq, fs=fs)
    flat = spectral_flatness(psd)

    # Pre-compute ACF once
    acf = _compute_acf(iq)

    # Hi-res PSD (nperseg=4096)
    _, psd_4k = welch(iq, fs=fs, nperseg=4096, return_onesided=False)

    # PSD similarity between chunks (lightweight)
    psd_sim_feats = psd_similarity_features(iq, fs=fs)

    base = {
        # Original 4 features
        "energy": energy,
        "spectral_flatness": flat,
        "mean_psd": float(np.mean(psd)),
        "max_psd": float(np.max(psd)),
        # Round-1 features
        "peak_to_mean_ratio": peak_to_mean_psd_ratio(psd),
        "amplitude_kurtosis": amplitude_kurtosis(iq),
        "autocorrelation_peak": autocorrelation_peak(iq, fs=fs, acf=acf),
        "subband_energy_variance": subband_energy_variance(iq, fs=fs),
        "spectral_entropy": spectral_entropy(psd),
        # Round-2 features
        "papr": papr(iq),
        "psd_kurtosis": psd_kurtosis(psd),
        "subband_energy_max_ratio": subband_energy_max_ratio(iq, fs=fs),
        # Round-3 features (spectral shape + phase + amplitude stats)
        "bandwidth_occupancy": bandwidth_occupancy(psd),
        "spectral_rolloff": spectral_rolloff(psd),
        "psd_skewness": psd_skewness(psd),
        "amplitude_std": amplitude_std(iq),
        "phase_std": phase_std(iq),
        "spectral_centroid": spectral_centroid(psd),
        "spectral_bandwidth": spectral_bandwidth(psd),
        "zero_crossing_rate": zero_crossing_rate(iq),
        "crest_factor": crest_factor(iq),
        "spectral_edge_density": spectral_edge_density(psd),
        # Round-4 features (hard-sample rescue)
        "energy_normalized_coherence": energy_normalized_coherence(iq, fs=fs, acf=acf),
        "spectral_peak_sharpness": spectral_peak_sharpness(psd),
        "temporal_energy_variance": temporal_energy_variance(iq),
        "psd_iqr": psd_iqr(psd),
        "subband_spectral_flatness_std": subband_spectral_flatness_std(iq, fs=fs),
        "cyclic_autocorrelation_score": cyclic_autocorrelation_score(iq, acf=acf),
        # Round-5 features (spectrum sensing detectors)
        "eigenvalue_ratio_mme": eigenvalue_ratio_mme(iq),
        "anderson_darling_stat": anderson_darling_stat(iq),
        "spectral_kurtosis_max": spectral_kurtosis_max(iq),
        # Round-6 features (multi-resolution + log-domain)
        "eigenvalue_ratio_mme_large": eigenvalue_ratio_mme_large(iq),
        "eigenvalue_ratio_mme_mid": eigenvalue_ratio_mme_mid(iq),
        "cyclic_autocorrelation_log": cyclic_autocorrelation_log(iq, acf=acf),
        # Round-7: Hi-res PSD (only flatness + entropy — rest had zero importance)
        "hires_spectral_flatness": hires_spectral_flatness(psd_4k),
        "hires_spectral_entropy": hires_spectral_entropy(psd_4k),
        # Round-8: PSD similarity between chunks
        "psd_similarity_mean": psd_sim_feats["psd_similarity_mean"],
        "psd_similarity_min": psd_sim_feats["psd_similarity_min"],
    }
    return base
