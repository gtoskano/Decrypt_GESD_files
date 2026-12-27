"""Tier-2 (Explicitly Boundary-Estimated) PNG Vertical-Dependency Solver.

STRICT PROVENANCE SEPARATION:
- This module is NOT called silently by default fail-closed exact recovery (`png_general.reconstruct`).
- It targets the specific `PNG_DEPENDENCIA_VERTICAL` case where 100% of surviving filtered
  residuals in a contiguous tail `[r_clean .. H-1]` are mathematically exact DEFLATE bytes
  (typically pure `Up` filter = 2), and ONLY the 1D top boundary vector `theta` (1 row of
  width W*C) was lost inside the encrypted prefix.
- Method for pure `Up` tails:
  1. Exact cumulative vertical differences S[r, x, c] = sum_{k=r_clean..r} e[k, x, c] (mod 256)
     -> 100% ORIGINAL DATA (zero approximation).
  2. Multi-scale Singer (2011) Angular Synchronization on S^1 (pure-NumPy shifted inverse-free
     power / Rayleigh-Ritz solver over offsets {1, 2, 3, 5, 8}) to estimate relative column
     shifts without 1D random-walk drift or 2pi phase-unwrapping slips.
  3. O(N) Smooth-Cut Global Shift estimator (plus optional Alpha=255 prior for RGBA) to align
     the single remaining scalar offset g in {0..255} per channel.
"""
import io
import numpy as np
from PIL import Image
import png_recovery as pr
import png_general as pg


def _smooth_cut_shift(X_rel):
    """Find global shift g in {0..255} minimizing smooth-pair wraparounds across 255<->0."""
    cut_hits = np.zeros(256, dtype=np.float64)
    for pair_a, pair_b in (
        (X_rel[:-1, :].ravel(), X_rel[1:, :].ravel()),
        (X_rel[:, :-1].ravel(), X_rel[:, 1:].ravel()),
    ):
        a = pair_a.astype(np.int32)
        b = pair_b.astype(np.int32)
        dc = (b - a) & 255
        fwd = (dc >= 1) & (dc <= 12)
        bwd = (dc >= 244) & (dc <= 255)
        for start, length in ((a[fwd], dc[fwd]), (b[bwd], 256 - dc[bwd])):
            if len(start) == 0:
                continue
            wt = 1.0 / length.astype(np.float64)
            diff_arr = np.zeros(256, dtype=np.float64)
            np.add.at(diff_arr, start, wt)
            end = (start + length) & 255
            np.add.at(diff_arr, end, -wt)
            base = float(wt[(start + length) >= 256].sum())
            cut_hits += base + np.cumsum(diff_arr)
    min_h = float(cut_hits.min())
    good = cut_hits <= min_h + 0.05 * (float(cut_hits.mean()) - min_h + 1e-6)
    if np.any(~good):
        bad_idx = np.where(~good)[0]
        all_idx = np.arange(256)
        dists = np.minimum(
            np.abs(all_idx[:, None] - bad_idx[None, :]),
            256 - np.abs(all_idx[:, None] - bad_idx[None, :]),
        ).min(axis=1)
        best_c = int(np.argmax(dists))
    else:
        best_c = int(np.argmin(cut_hits))
    return (255 - best_c) & 255


def _top_eigenvector_banded_hermitian(W, edges, deg, k_steps=90):
    """Pure-NumPy normalized Hermitian top eigenvector via reorthogonalized Lanczos.

    Avoids the slow O(W^2) convergence of power iteration on 1D banded graphs while
    requiring zero SciPy dependency; matches scipy.sparse.linalg.eigsh in <0.15s.
    """
    inv_sd = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    def matvec(v):
        u = v * inv_sd
        out = np.zeros(W, dtype=np.complex128)
        for step, z_arr in edges:
            out[step:] += z_arr * u[:-step]
            out[:-step] += np.conj(z_arr) * u[step:]
        return out * inv_sd

    m = min(k_steps, W)
    Q = np.zeros((m, W), dtype=np.complex128)
    q = np.sqrt(np.maximum(deg, 1e-12)).astype(np.complex128)
    for step, z_arr in edges:
        if step == 1:
            ang = np.zeros(W, dtype=np.float64)
            ang[1:] = np.cumsum(np.angle(z_arr))
            q = np.exp(1j * ang) * np.sqrt(np.maximum(deg, 1e-12))
            break
    q /= max(float(np.linalg.norm(q)), 1e-12)
    Q[0] = q
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(m, dtype=np.float64)
    k_eff = m
    for j in range(m):
        w = matvec(Q[j])
        if j > 0:
            w -= betas[j - 1] * Q[j - 1]
        a = float(np.real(np.vdot(Q[j], w)))
        alphas[j] = a
        w -= a * Q[j]
        if j > 0:
            coeffs = Q[:j + 1].conj() @ w
            w -= coeffs @ Q[:j + 1]
        b = float(np.linalg.norm(w))
        if b < 1e-12 or j == m - 1:
            k_eff = j + 1
            break
        betas[j] = b
        Q[j + 1] = w / b
    T = np.diag(alphas[:k_eff])
    if k_eff > 1:
        T += np.diag(betas[:k_eff - 1], 1) + np.diag(betas[:k_eff - 1], -1)
    _, evecs = np.linalg.eigh(T)
    v = evecs[:, -1] @ Q[:k_eff]
    return v * inv_sd


def solve_up_tail_angular_sync(res_clean, col_ok_mask=None, alpha_prior=False):
    """Reconstruct a pure-Up (Filter 2) tail via Angular Synchronization + Smooth-Cut.

    Input `res_clean` (R, W, C) MUST contain 100% exact DEFLATE filtered residuals on all
    columns where `col_ok_mask[x, c]` is True. Tainted columns are ignored during sync.
    Returns (reconstructed_uint8[R, W, C], estimated_theta_uint8[W, C], sync_coherence).
    """
    R, W, C = res_clean.shape
    S = np.cumsum(res_clean.astype(np.int32), axis=0) & 255
    all256 = np.arange(256, dtype=np.int32)
    dm = np.minimum(np.abs(all256[:, None] - all256[None, :]), 256 - np.abs(all256[:, None] - all256[None, :])).astype(np.float32)
    kern = np.minimum(dm, 32.0) ** 1.2
    two_pi = 2.0 * np.pi / 256.0
    offsets = (1, 2, 3, 5, 8, 13, 21)
    weights = (1.0, 0.7, 0.45, 0.25, 0.14, 0.08, 0.05)

    out = np.zeros((R, W, C), dtype=np.uint8)
    theta = np.zeros((W, C), dtype=np.uint8)
    coherences = []

    for c in range(C):
        is_alpha = alpha_prior and (C in (2, 4)) and (c == C - 1)
        col_ok = np.ones(W, dtype=bool) if col_ok_mask is None else col_ok_mask[:, c]
        valid_cols = np.where(col_ok)[0]
        if len(valid_cols) < 16:
            continue
        # Compress to clean columns so angular sync connects cleanly across any tainted gap!
        Sc = S[:, valid_cols, c]
        Wc = len(valid_cols)
        deg = np.zeros(Wc, dtype=np.float64)
        edges = []
        for step, w0 in zip(offsets, weights):
            if step >= Wc:
                continue
            z_arr = np.zeros(Wc - step, dtype=np.complex128)
            for idx in range(Wc - step):
                x = idx + step
                # Downweight edges jumping over a wide tainted column gap
                gap = int(valid_cols[x] - valid_cols[idx])
                w_eff = w0 * (step / float(max(gap, step)))
                D = (Sc[:, idx] - Sc[:, x]) & 255
                hist = np.bincount(D, minlength=256).astype(np.float32)
                costs = kern @ hist
                d = int(np.argmin(costs))
                med = float(np.median(costs))
                conf = w_eff * max(0.02, (med - float(costs[d])) / max(med, 1e-6))
                z_arr[idx] = conf * np.exp(1j * two_pi * d)
                deg[x] += conf
                deg[idx] += conf
            edges.append((step, z_arr))

        v = _top_eigenvector_banded_hermitian(Wc, edges, deg)
        ang = np.angle(v)
        rel_i = np.round(ang / two_pi).astype(np.int32) & 255

        if edges and edges[0][0] == 1:
            z1 = edges[0][1]
            pred_d = np.exp(1j * two_pi * ((rel_i[1:] - rel_i[:-1]) & 255))
            coh = float(
                np.abs(np.sum(np.abs(z1) * np.real(np.conj(pred_d) * (z1 / np.maximum(np.abs(z1), 1e-12)))))
                / max(float(np.sum(np.abs(z1))), 1e-12)
            )
            coherences.append(coh)

        X_rel = (Sc + rel_i[None, :]) & 255
        if is_alpha:
            best_g = int(np.argmin([float(np.abs(((X_rel + g) & 255) - 255).mean()) for g in range(256)]))
        else:
            best_g = _smooth_cut_shift(X_rel)
        th_f = (rel_i + best_g) & 255
        theta[valid_cols, c] = th_f.astype(np.uint8)
        out[:, valid_cols, c] = ((X_rel + best_g) & 255).astype(np.uint8)

    mean_coh = round(float(np.mean(coherences)) if coherences else 0.0, 4)
    return out, theta, mean_coh


def reconstruct_estimated_up_boundary(d, hint=1242):
    """Explicit Tier-2 recovery for pure-Up PNG_DEPENDENCIA_VERTICAL streams.

    Never claims byte-exact original pixels: strictly reports that 100% of filtered
    residuals on opaque columns are exact original DEFLATE bytes while the 1D top
    boundary row (theta) was estimated via Singer (2011) Angular Synchronization +
    Smooth-Cut. Any column with LZ77-tainted bytes remains transparent.
    """
    s, idat_count, _, _ = pr.extract(d)
    for a, b, c in pg.candidates(s):
        geos = pg.geometry(a, b, c, hint)
        for _, w, ch, h in geos[:6]:
            step = w * ch + 1
            off = len(a) - h * step
            aa = np.frombuffer(a[off:], dtype=np.uint8).reshape(h, step)
            bb = np.frombuffer(b[off:], dtype=np.uint8).reshape(h, step)
            cc = np.frombuffer(c[off:], dtype=np.uint8).reshape(h, step)
            same = (aa == bb) & (aa == cc)
            f_ok = same[:, 0] & (aa[:, 0] == 2)
            res_ok = same[:, 1:].reshape(h, w, ch)
            # Find longest contiguous suffix of Filter-2 (Up) rows with >= 60% clean columns
            bad_f = np.where(~f_ok)[0]
            f_start = int(bad_f[-1] + 1) if len(bad_f) else 0
            if h - f_start < 16:
                continue
            # Pick earliest r_clean >= f_start maximizing (clean_cols * remaining_rows)
            best_r = None
            best_area = 0
            for r in range(f_start, h - 15):
                clean_px_cols = res_ok[r:].all(axis=0).all(axis=1)
                n_clean = int(clean_px_cols.sum())
                if n_clean >= max(32, int(0.50 * w)):
                    area = n_clean * (h - r)
                    if area > best_area:
                        best_area = area
                        best_r = r
            if best_r is None:
                continue
            R = h - best_r
            res_clean = aa[best_r:, 1:].reshape(R, w, ch)
            col_ok = res_ok[best_r:].all(axis=0)  # (w, ch)
            rec, _theta, coh = solve_up_tail_angular_sync(res_clean, col_ok_mask=col_ok, alpha_prior=(ch == 4))
            px_col_ok = col_ok.all(axis=1)
            rgba = np.zeros((R, w, 4), dtype=np.uint8)
            if ch == 1:
                rgba[:, :, 0] = rgba[:, :, 1] = rgba[:, :, 2] = rec[:, :, 0]
                rgba[:, :, 3] = 255
            elif ch == 2:
                rgba[:, :, 0] = rgba[:, :, 1] = rgba[:, :, 2] = rec[:, :, 0]
                rgba[:, :, 3] = rec[:, :, 1]
            elif ch == 3:
                rgba[:, :, :3] = rec
                rgba[:, :, 3] = 255
            else:
                rgba[:, :, :] = rec
            rgba[:, ~px_col_ok, :] = 0
            buf = io.BytesIO()
            Image.fromarray(rgba, mode='RGBA').save(buf, 'PNG')
            return buf.getvalue(), dict(
                ancho=w,
                filas=R,
                canales_estimados=ch,
                idat_validos=idat_count,
                columnas_residuales_exactos=int(px_col_ok.sum()),
                capa_original='RESIDUALES_UP_EXACTOS_100PCT',
                coeficientes_originales='RESIDUALES_UP_DEFLATE_EXACTOS_EN_COLUMNAS_OPACAS',
                parametros_estimados=['ancho', 'canales', 'frontera_superior_1d_theta', 'desplazamiento_global_g'],
                pixeles_reconstruidos='INTEGRACION_DE_RESIDUALES_ORIGINALES_CON_FRONTERA_1D_ESTIMADA',
                frontera_superior_estimada=True,
                coherencia_sincronizacion_angular=coh,
                perfil='PNG Up con frontera 1D estimada (Nivel 2)',
                nota=(
                    '100% de los residuales verticales (filtro Up) en columnas opacas son datos originales exactos de DEFLATE; '
                    'únicamente la fila frontera inicial (1D) y el desplazamiento global fueron estimados '
                    'mediante sincronización angular en S^1. Columnas con dependencia LZ77 quedan transparentes.'
                ),
            )
    raise pr.RecoveryError('No se halló cola contigua con suficientes columnas exactas de filtro Up.')
