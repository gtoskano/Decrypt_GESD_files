"""Phase 4 P1-JPEG: Calibrated OOD-Aware Bitstream Diagnostic Classifier.

Addresses Issue #1 P1-JPEG classifier requirements:
- Strict 3-way split grouped by scene AND encoder: Train -> Calibration -> Unseen Test
  (including unseen encoder `ffmpeg_mjpeg`, varied sizes 4-12 KiB / 25-40 KiB / 60-100 KiB,
  varied subsamplings 4:2:0 / 4:2:2 / 4:4:4, and byte-stuffed random noise!).
- Fits Temperature Scaling (T*) on held-out calibration split and reports Expected
  Calibration Error (ECE) before vs after calibration.
- Supports explicit `UNKNOWN_OOD` abstention via Mahalanobis distance & calibrated
  max-probability threshold, plus edge-case guards for empty/short (<512 B) and
  multi-marker (>2 internal non-stuffed markers) inputs.
- Strictly labeled as non-conclusive diagnostic orientation (`DIAGNOSTICO_CALIBRADO_NO_CONCLUYENTE`).
"""
import io
import math
import re
import shutil
import numpy as np
from PIL import Image

from jpeg_progressive import parse_surviving_scans
from experimental.phase3.jpeg_phase3_research import (
    FEATURE_NAMES,
    _generate_diverse_scene,
    extract_phase3_bitstream_features,
)
from experimental.phase4.jpeg_dht_exact import (
    encode_jpeg_with_encoder,
    make_stuffed_random_noise,
)

CLASSES_V4 = (
    'BASELINE_STD',
    'BASELINE_OPT',
    'PROG_AH0_SPECTRAL',
    'PROG_AH1_REFINE',
    'STUFFED_NOISE',
    'RANDOM_NOISE',
)


def _softmax(logits, temp=1.0):
    z = logits / max(float(temp), 1e-3)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_ece(probs, y_true, n_bins=10):
    """Expected Calibration Error (ECE) over calibrated predicted probabilities."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    ece = 0.0
    n = max(len(y_true), 1)
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return round(ece, 4)


class CalibratedSuffixClassifier:
    """Temperature-scaled regularized LDA with Mahalanobis OOD + confidence abstention."""

    def __init__(self, reg=0.20, min_conf=0.55, ood_quantile=0.985):
        self.reg = reg
        self.min_conf = min_conf
        self.ood_quantile = ood_quantile
        self.classes = CLASSES_V4
        self.mu = None
        self.sd = None
        self.means = None
        self.inv_cov = None
        self.temperature = 1.0
        self.ood_md2_thresh = 1e9
        self.cal_ece_before = None
        self.cal_ece_after = None

    def _raw_logits_and_md2(self, X):
        Z = (X - self.mu) / self.sd
        n_cls = len(self.classes)
        logits = np.zeros((len(Z), n_cls), dtype=np.float64)
        md2 = np.zeros((len(Z), n_cls), dtype=np.float64)
        for c in range(n_cls):
            diff = Z - self.means[c]
            quad = np.einsum('ni,ij,nj->n', diff, self.inv_cov, diff)
            md2[:, c] = quad
            logits[:, c] = -0.5 * quad
        return logits, np.min(md2, axis=1)

    def fit_and_calibrate(self, X_train, y_train, X_cal, y_cal):
        self.mu = X_train.mean(axis=0)
        self.sd = X_train.std(axis=0) + 1e-8
        Z_tr = (X_train - self.mu) / self.sd
        n_cls = len(self.classes)
        d = X_train.shape[1]
        self.means = np.zeros((n_cls, d), dtype=np.float64)
        cov = np.zeros((d, d), dtype=np.float64)
        for c in range(n_cls):
            Zc = Z_tr[y_train == c]
            if len(Zc) == 0:
                continue
            self.means[c] = Zc.mean(axis=0)
            diff = Zc - self.means[c]
            cov += diff.T @ diff
        cov = cov / max(len(Z_tr) - n_cls, 1) + self.reg * np.eye(d)
        self.inv_cov = np.linalg.inv(cov)

        # Calibrate temperature T* minimizing held-out NLL on X_cal, y_cal
        logits_cal, md2_cal = self._raw_logits_and_md2(X_cal)
        probs_raw = _softmax(logits_cal, 1.0)
        self.cal_ece_before = compute_ece(probs_raw, y_cal)

        best_t, best_nll = 1.0, 1e18
        for t in np.geomspace(0.25, 25.0, 120):
            pr = _softmax(logits_cal, float(t))
            p_true = np.clip(pr[np.arange(len(y_cal)), y_cal], 1e-12, 1.0)
            nll = -float(np.mean(np.log(p_true)))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        self.temperature = round(best_t, 4)
        probs_cal = _softmax(logits_cal, self.temperature)
        self.cal_ece_after = compute_ece(probs_cal, y_cal)
        self.ood_md2_thresh = float(np.quantile(md2_cal, self.ood_quantile)) * 1.35
        return self

    def predict_one(self, raw_scan_stuffed):
        """Predict calibrated diagnostic class or abstain (`UNKNOWN_OOD` / edge guards)."""
        if not raw_scan_stuffed or len(raw_scan_stuffed) < 512:
            return dict(
                categoria='DIAGNOSTICO_CALIBRADO_NO_CONCLUYENTE',
                predicted_class='UNKNOWN_OOD',
                abstained=True,
                abstention_reason='input_empty_or_too_short(<512B)',
                calibrated_probabilities={},
                md2=None,
            )
        # Check for multiple internal non-stuffed markers (except RST0..RST7)
        internal_mks = [m.group(0) for m in re.finditer(rb'\xff(?!\x00)[\x01-\xfe]', raw_scan_stuffed)]
        non_rst = [m for m in internal_mks if not (0xD0 <= m[1] <= 0xD7)]
        if len(non_rst) >= 2 and (len(non_rst) / max(len(raw_scan_stuffed) / 1024.0, 1e-6)) < 0.8:
            # Structured multi-marker suffix (e.g., multiple SOS/DHT/APP segments, not random noise)
            return dict(
                categoria='DIAGNOSTICO_CALIBRADO_NO_CONCLUYENTE',
                predicted_class='UNKNOWN_OOD',
                abstained=True,
                abstention_reason=f'multi_marker_structured_suffix(n={len(non_rst)})',
                calibrated_probabilities={},
                md2=None,
            )

        fv = extract_phase3_bitstream_features(raw_scan_stuffed)[None, :]
        logits, md2_arr = self._raw_logits_and_md2(fv)
        probs = _softmax(logits, self.temperature)[0]
        md2 = float(md2_arr[0])
        best_i = int(np.argmax(probs))
        best_p = float(probs[best_i])

        if md2 > self.ood_md2_thresh:
            return dict(
                categoria='DIAGNOSTICO_CALIBRADO_NO_CONCLUYENTE',
                predicted_class='UNKNOWN_OOD',
                abstained=True,
                abstention_reason=f'mahalanobis_ood(md2={md2:.1f}>{self.ood_md2_thresh:.1f})',
                top_candidate=self.classes[best_i],
                calibrated_probabilities={self.classes[c]: round(float(probs[c]), 4) for c in range(len(self.classes))},
                md2=round(md2, 2),
            )
        if best_p < self.min_conf:
            return dict(
                categoria='DIAGNOSTICO_CALIBRADO_NO_CONCLUYENTE',
                predicted_class='UNKNOWN_OOD',
                abstained=True,
                abstention_reason=f'low_calibrated_confidence({best_p:.3f}<{self.min_conf})',
                top_candidate=self.classes[best_i],
                calibrated_probabilities={self.classes[c]: round(float(probs[c]), 4) for c in range(len(self.classes))},
                md2=round(md2, 2),
            )
        return dict(
            categoria='DIAGNOSTICO_CALIBRADO_NO_CONCLUYENTE',
            predicted_class=self.classes[best_i],
            abstained=False,
            abstention_reason=None,
            calibrated_probabilities={self.classes[c]: round(float(probs[c]), 4) for c in range(len(self.classes))},
            md2=round(md2, 2),
        )


def _sample_cohort(scene_seeds, encoders, qualities, subsamplings, tail_sizes, rng_seed=99):
    rng = np.random.default_rng(rng_seed)
    X_rows, y_rows, meta_rows = [], [], []
    for sd in scene_seeds:
        arr = _generate_diverse_scene(1280, 960, seed=sd)
        for enc in encoders:
            if enc == 'cjpeg9' and not shutil.which('cjpeg'):
                continue
            if enc == 'ffmpeg_mjpeg' and not shutil.which('ffmpeg'):
                continue
            for q in qualities:
                for sub in subsamplings:
                    tail_b = int(rng.choice(tail_sizes))
                    # 0: BASELINE_STD
                    r0 = encode_jpeg_with_encoder(arr, enc, quality=q, subsampling=sub, optimize=False, progressive=False)
                    s0 = r0.index(b'\xff\xda')
                    sc0 = r0[s0 + 2 + int.from_bytes(r0[s0 + 2:s0 + 4], 'big'):-2]
                    if len(sc0) >= 2048:
                        X_rows.append(extract_phase3_bitstream_features(sc0[-tail_b:]))
                        y_rows.append(0)
                        meta_rows.append((enc, sd, q, sub, len(sc0[-tail_b:])))

                    # 1: BASELINE_OPT
                    r1 = encode_jpeg_with_encoder(arr, enc, quality=q, subsampling=sub, optimize=True, progressive=False)
                    s1 = r1.index(b'\xff\xda')
                    sc1 = r1[s1 + 2 + int.from_bytes(r1[s1 + 2:s1 + 4], 'big'):-2]
                    if len(sc1) >= 2048:
                        X_rows.append(extract_phase3_bitstream_features(sc1[-tail_b:]))
                        y_rows.append(1)
                        meta_rows.append((enc, sd, q, sub, len(sc1[-tail_b:])))

                    # 2 & 3: Progressive (encoders supporting SOF2: pillow_turbo, cjpeg9)
                    if enc != 'ffmpeg_mjpeg':
                        rp = encode_jpeg_with_encoder(arr, enc, quality=q, subsampling=sub, optimize=True, progressive=True)
                        scans = parse_surviving_scans(rp)
                        ah0 = [s for s in scans if len(s['comps']) == 1 and s['ah'] == 0 and s['ss'] >= 1 and len(s['scan_bytes']) >= 2048]
                        ah1 = [s for s in scans if len(s['comps']) == 1 and s['ah'] > 0 and s['al'] == 0 and len(s['scan_bytes']) >= 2048]
                        if ah0:
                            X_rows.append(extract_phase3_bitstream_features(ah0[-1]['scan_bytes'][-tail_b:]))
                            y_rows.append(2)
                            meta_rows.append((enc, sd, q, sub, len(ah0[-1]['scan_bytes'][-tail_b:])))
                        if ah1:
                            X_rows.append(extract_phase3_bitstream_features(ah1[-1]['scan_bytes'][-tail_b:]))
                            y_rows.append(3)
                            meta_rows.append((enc, sd, q, sub, len(ah1[-1]['scan_bytes'][-tail_b:])))

                    # 4: STUFFED_NOISE (random noise WITH realistic JPEG 0xFF 0x00 stuffing!)
                    sn, _ = make_stuffed_random_noise(tail_b, seed=int(rng.integers(1, 10**7)), ff00_per_kb=float(rng.uniform(2.0, 7.0)))
                    X_rows.append(extract_phase3_bitstream_features(sn))
                    y_rows.append(4)
                    meta_rows.append(('noise_stuffed', sd, q, sub, len(sn)))

                    # 5: RANDOM_NOISE (raw uniform random bytes)
                    rn = rng.integers(0, 256, tail_b, dtype=np.uint8).tobytes()
                    X_rows.append(extract_phase3_bitstream_features(rn))
                    y_rows.append(5)
                    meta_rows.append(('noise_raw', sd, q, sub, len(rn)))

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int32), meta_rows


def evaluate_calibrated_classifier_unseen_encoder(seed=2026):
    """Train on pillow_turbo + cjpeg9 (scenes 3000..3007), calibrate on unseen scenes (3010..3013),
    and test strictly on UNSEEN scenes (3020..3025) including UNSEEN encoder `ffmpeg_mjpeg`
    and varied tail sizes (6 KiB, 10 KiB, 32 KiB, 72 KiB) + stuffed noise + OOD traps!
    """
    X_tr, y_tr, _ = _sample_cohort(
        scene_seeds=range(3000, 3008),
        encoders=('pillow_turbo', 'cjpeg9'),
        qualities=(72, 82, 90),
        subsamplings=('420', '444'),
        tail_sizes=(8192, 24576, 49152),
        rng_seed=seed,
    )
    X_cal, y_cal, _ = _sample_cohort(
        scene_seeds=range(3010, 3014),
        encoders=('pillow_turbo', 'cjpeg9'),
        qualities=(75, 85),
        subsamplings=('420', '422'),
        tail_sizes=(6144, 12288, 32768),
        rng_seed=seed + 1,
    )
    clf = CalibratedSuffixClassifier(reg=0.20, min_conf=0.55, ood_quantile=0.985)
    clf.fit_and_calibrate(X_tr, y_tr, X_cal, y_cal)

    # Test on unseen scenes across BOTH seen encoders AND unseen encoder `ffmpeg_mjpeg`!
    test_encs = ('pillow_turbo', 'cjpeg9', 'ffmpeg_mjpeg')
    X_te, y_te, meta_te = _sample_cohort(
        scene_seeds=range(3020, 3025),
        encoders=test_encs,
        qualities=(72, 85),
        subsamplings=('420', '422'),
        tail_sizes=(6144, 10240, 32768, 73728),
        rng_seed=seed + 2,
    )
    logits_te, md2_te = clf._raw_logits_and_md2(X_te)
    probs_te = _softmax(logits_te, clf.temperature)
    test_ece = compute_ece(probs_te, y_te)

    n_cls = len(CLASSES_V4)
    # Confusion matrix with extra final column for UNKNOWN_OOD abstention!
    conf = np.zeros((n_cls, n_cls + 1), dtype=np.int32)
    unseen_enc_total = 0
    unseen_enc_correct = 0
    unseen_enc_abstained = 0
    for i in range(len(y_te)):
        yt = int(y_te[i])
        best_i = int(np.argmax(probs_te[i]))
        best_p = float(probs_te[i, best_i])
        is_abs = (md2_te[i] > clf.ood_md2_thresh) or (best_p < clf.min_conf)
        pred_col = n_cls if is_abs else best_i
        conf[yt, pred_col] += 1
        if meta_te[i][0] == 'ffmpeg_mjpeg':
            unseen_enc_total += 1
            if is_abs:
                unseen_enc_abstained += 1
            elif best_i == yt:
                unseen_enc_correct += 1

    # OOD & edge-case checks: empty, short (200 B), all-zero constant bytes, structured multi-marker
    ood_checks = {
        'empty': clf.predict_one(b'')['abstained'],
        'short_200B': clf.predict_one(b'\xaa' * 200)['abstained'],
        'constant_zero_8KB': clf.predict_one(b'\x00' * 8192)['abstained'],
        'multi_marker_8KB': clf.predict_one(b'\x11' * 2000 + b'\xff\xda\x00\x08' + b'\x22' * 2000 + b'\xff\xc4\x00\x08' + b'\x33' * 2000)['abstained'],
    }
    total_te = int(conf.sum())
    total_abs = int(conf[:, n_cls].sum())
    non_abs_correct = int(np.trace(conf[:, :n_cls]))
    non_abs_total = max(total_te - total_abs, 1)

    return dict(
        classes=CLASSES_V4 + ('UNKNOWN_OOD',),
        n_train=int(len(y_tr)),
        n_cal=int(len(y_cal)),
        n_test=total_te,
        temperature=clf.temperature,
        cal_ece_before=clf.cal_ece_before,
        cal_ece_after=clf.cal_ece_after,
        test_ece=test_ece,
        abstention_rate=round(total_abs / max(total_te, 1), 4),
        accuracy_on_non_abstained=round(non_abs_correct / float(non_abs_total), 4),
        unseen_encoder_ffmpeg=dict(
            total=unseen_enc_total,
            correct=unseen_enc_correct,
            abstained=unseen_enc_abstained,
            acc_on_non_abstained=round(unseen_enc_correct / max(unseen_enc_total - unseen_enc_abstained, 1), 4),
        ),
        confusion_matrix=conf.tolist(),
        ood_edge_guards_all_abstained=all(ood_checks.values()),
        ood_edge_details=ood_checks,
        classifier=clf,
    )
