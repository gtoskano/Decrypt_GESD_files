"""Progressive (SOF2) / Non-Interleaved JPEG surviving-scan recovery & bitstream forensics.

Rigorously separates:
- Original recovered data: exact surviving AC (or DC+AC) DCT coefficients decoded
  directly from intact DHT + SOS segments in the surviving suffix (DC=0 when DC
  scan was encrypted; zero invented high-frequency or low-frequency content).
- Optional experimental estimation: 2D Poisson DC integration from AC seam continuity
  (only exposed via an explicit separate helper, never mixed silently into the
  original AC-only output).
- Statistical bitstream forensics: classifies un-synchronizable JPEG suffixes into
  unknown optimized Huffman (optimize=True), refinement-only progressive tails,
  or non-entropy/encrypted payloads.
"""
import io
import math
import re
import numpy as np
from PIL import Image
from png_recovery import RecoveryError, KNOWN_PREFIX, FOOTER
from jpeg_recovery import find_eoi_candidates, header as std_header

_NON_STUFFED_RE = re.compile(rb'\xff+(?!\x00)')

ZIGZAG_RC = (
    (0,0),(0,1),(1,0),(2,0),(1,1),(0,2),(0,3),(1,2),
    (2,1),(3,0),(4,0),(3,1),(2,2),(1,3),(0,4),(0,5),
    (1,4),(2,3),(3,2),(4,1),(5,0),(6,0),(5,1),(4,2),
    (3,3),(2,4),(1,5),(0,6),(0,7),(1,6),(2,5),(3,4),
    (4,3),(5,2),(6,1),(7,0),(7,1),(6,2),(5,3),(4,4),
    (3,5),(2,6),(1,7),(2,7),(3,6),(4,5),(5,4),(6,3),
    (7,2),(7,3),(6,4),(5,5),(4,6),(3,7),(4,7),(5,6),
    (6,5),(7,4),(7,5),(6,6),(5,7),(6,7),(7,6),(7,7),
)
ZZ_R = np.array([r for r, _ in ZIGZAG_RC], dtype=np.int32)
ZZ_C = np.array([c for _, c in ZIGZAG_RC], dtype=np.int32)

BASE_LUMA_Q = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99],
], dtype=np.float64)


def _idct_basis_1d():
    u = np.arange(8, dtype=np.float64)
    y = np.arange(8, dtype=np.float64)[:, None]
    alpha = np.full(8, math.sqrt(2.0 / 8.0))
    alpha[0] = math.sqrt(1.0 / 8.0)
    return alpha[None, :] * np.cos((2.0 * y + 1.0) * u[None, :] * math.pi / 16.0)


IDCT_1D = _idct_basis_1d()


def _build_lookup(bits, vals):
    lookup = [0] * 65536
    c = 0
    idx = 0
    for L, cnt in enumerate(bits, 1):
        for _ in range(cnt):
            v = vals[idx]
            idx += 1
            if c >= (1 << L):
                return None
            start = c << (16 - L)
            stop = start + (1 << (16 - L))
            lookup[start:stop] = [(L << 8) | v] * (stop - start)
            c += 1
        c <<= 1
    return lookup


def parse_surviving_scans(raw_suffix):
    """Parse intact DHT (0xFFC4) and SOS (0xFFDA) segments inside raw_suffix.

    Returns list of dicts with keys:
      offset, comps [(cid, td, ta)], ss, se, ah, al, scan_bytes, dhts (snapshot)
    """
    dhts = {}
    scans = []
    i = 0
    end = len(raw_suffix)
    while i < end - 3:
        if raw_suffix[i] != 0xff:
            i += 1
            continue
        m_start = i
        while i < end and raw_suffix[i] == 0xff:
            i += 1
        if i >= end:
            break
        mk = raw_suffix[i]
        i += 1
        if mk == 0x00 or mk in (0x01, 0xd8, 0xd9) or 0xd0 <= mk <= 0xd7:
            continue
        if i + 2 > end:
            break
        seg_len = int.from_bytes(raw_suffix[i:i + 2], 'big')
        if seg_len < 2 or i + seg_len > end:
            continue
        part = raw_suffix[i + 2:i + seg_len]
        if mk == 0xc4:
            j = 0
            while j + 17 <= len(part):
                tid = part[j]
                bits = tuple(part[j + 1:j + 17])
                j += 17
                tot = sum(bits)
                if j + tot > len(part):
                    break
                vals = tuple(part[j:j + tot])
                j += tot
                lk = _build_lookup(bits, vals)
                if lk is not None:
                    dhts[tid] = lk
            i += seg_len
        elif mk == 0xda and len(part) >= 6:
            ns = part[0]
            if 1 <= ns <= 4 and len(part) == 1 + 2 * ns + 3:
                comps = [
                    (part[1 + 2 * k], part[2 + 2 * k] >> 4, part[2 + 2 * k] & 15)
                    for k in range(ns)
                ]
                ss, se, ah_al = part[1 + 2 * ns:4 + 2 * ns]
                ah, al = ah_al >> 4, ah_al & 15
                if ss <= se <= 63 and ah <= 13 and al <= 13:
                    data_start = i + seg_len
                    k = data_start
                    while k < end - 1:
                        if raw_suffix[k] == 0xff and raw_suffix[k + 1] != 0x00:
                            # Stop at any non-stuffed marker except RST0..RST7
                            if not (0xd0 <= raw_suffix[k + 1] <= 0xd7):
                                break
                        k += 1
                    scan_raw = raw_suffix[data_start:k]
                    while scan_raw.endswith(b'\xff') and not scan_raw.endswith(b'\xff\x00'):
                        scan_raw = scan_raw[:-1]
                    scans.append(dict(
                        offset=m_start,
                        comps=comps,
                        ss=ss,
                        se=se,
                        ah=ah,
                        al=al,
                        scan_bytes=scan_raw,
                        dhts=dict(dhts),
                    ))
                    i = k
                    continue
            i += seg_len
        else:
            i += seg_len
    return scans


def decode_progressive_ac_first(scan_bytes, act_lookup, ss, se, al):
    """Exact ITU-T T.81 G.1.2.2 progressive Ah=0 AC scan decoder (with EOBRUN).

    Rejects scans containing restart markers or invalid codewords.
    Returns (blocks_int16[N, 64], rem_bits) or None.
    """
    if re.search(rb'\xff(?!\x00)', scan_bytes):
        return None
    unstuffed = scan_bytes.replace(b'\xff\x00', b'\xff')
    if len(unstuffed) < 16:
        return None
    d = unstuffed + b'\0\0\0'
    end_bits = len(unstuffed) * 8
    p = 0
    blocks = []
    eobrun = 0
    max_blocks = 250000
    while end_bits - p > 7 and len(blocks) < max_blocks:
        coeffs = np.zeros(64, dtype=np.int16)
        if eobrun > 0:
            eobrun -= 1
            blocks.append(coeffs)
            continue
        k = ss
        while k <= se:
            if p >= end_bits:
                return None
            idx = p >> 3
            w16 = ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
            v = act_lookup[w16]
            bits = v >> 8
            sym = v & 255
            if not bits:
                return None
            p += bits
            run = sym >> 4
            size = sym & 15
            if size == 0:
                if run == 15:
                    k += 16
                    if k > se + 1:
                        return None
                else:
                    if run > 0:
                        if p + run > end_bits:
                            return None
                        idx = p >> 3
                        ext = (
                            ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
                        ) >> (16 - run)
                        p += run
                        eobrun = (1 << run) + ext - 1
                    break
            else:
                k += run
                if k > se or p + size > end_bits:
                    return None
                idx = p >> 3
                val = (
                    ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
                ) >> (16 - size)
                p += size
                if val < (1 << (size - 1)):
                    val -= ((1 << size) - 1)
                coeffs[k] = val << al
                k += 1
        blocks.append(coeffs)
    if p > end_bits or eobrun > 0 or len(blocks) < 256:
        return None
    rem = end_bits - p
    if rem:
        idx = p >> 3
        pad = (((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535) >> (16 - rem)
        if pad not in (0, (1 << rem) - 1):
            return None
    return np.array(blocks, dtype=np.int16), rem


def apply_progressive_ac_refine(blocks, scan_bytes, act_lookup, ss, se, al):
    """Apply exact ITU-T T.81 G.1.2.3 AC successive approximation refinement (Ah -> Al) in-place.

    Requires `blocks` to already hold the exact non-zero state from the preceding scan(s)
    covering [ss..se]. Returns updated blocks copy if exact decode reaches EOF cleanly, else None.
    """
    if re.search(rb'\xff(?!\x00)', scan_bytes):
        return None
    unstuffed = scan_bytes.replace(b'\xff\x00', b'\xff')
    if len(unstuffed) < 16:
        return None
    d = unstuffed + b'\0\0\0'
    end_bits = len(unstuffed) * 8
    p = 0
    out = blocks.copy()
    p1 = 1 << al
    m1 = -p1
    eobrun = 0
    n_blk = len(out)

    def read_bit():
        nonlocal p
        if p >= end_bits:
            return -1
        b = (d[p >> 3] >> (7 - (p & 7))) & 1
        p += 1
        return b

    for bi in range(n_blk):
        c = out[bi]
        if eobrun > 0:
            # Refine remaining nonzero coefficients in [ss..se]
            for k in range(ss, se + 1):
                if c[k] != 0:
                    bit = read_bit()
                    if bit < 0:
                        return None
                    if bit:
                        c[k] += p1 if c[k] > 0 else m1
            eobrun -= 1
            continue

        k = ss
        while k <= se:
            if p >= end_bits:
                return None
            idx = p >> 3
            w16 = ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
            v = act_lookup[w16]
            bits = v >> 8
            sym = v & 255
            if not bits:
                return None
            p += bits
            run = sym >> 4
            size = sym & 15
            new_val = 0
            if size == 1:
                bit = read_bit()
                if bit < 0:
                    return None
                new_val = p1 if bit else m1
            elif size != 0:
                return None
            elif run != 15:
                # EOBRUN
                if run > 0:
                    if p + run > end_bits:
                        return None
                    idx = p >> 3
                    ext = (
                        ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
                    ) >> (16 - run)
                    p += run
                    eobrun = (1 << run) + ext
                else:
                    eobrun = 1
                # Finish refining current block [k..se]
                for kk in range(k, se + 1):
                    if c[kk] != 0:
                        bit = read_bit()
                        if bit < 0:
                            return None
                        if bit:
                            c[kk] += p1 if c[kk] > 0 else m1
                eobrun -= 1
                break

            # Advance across `run` zero coefficients while refining any nonzero ones along the way
            while k <= se:
                if c[k] != 0:
                    bit = read_bit()
                    if bit < 0:
                        return None
                    if bit:
                        c[k] += p1 if c[k] > 0 else m1
                else:
                    if run == 0:
                        if size == 1:
                            c[k] = new_val
                        k += 1
                        break
                    run -= 1
                k += 1
            else:
                if size == 1 or run > 0:
                    return None

    rem = end_bits - p
    if rem < 0 or rem > 7 or eobrun != 0:
        return None
    if rem:
        idx = p >> 3
        pad = (((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535) >> (16 - rem)
        if pad not in (0, (1 << rem) - 1):
            return None
    return out


def infer_ac_block_grid(blocks, q_mat=BASE_LUMA_Q * 0.25):
    """Infer exact (w_blk, h_blk) for a full-frame surviving AC-only progressive scan.

    Uses the exact divisor constraint (w_blk * h_blk == len(blocks)) combined with
    zero-mean vertical AC seam continuity across 8x8 block boundaries.
    Returns (w_blk, h_blk, ratio) or None.
    """
    n_b = len(blocks)
    divs = [w for w in range(16, 1251) if n_b % w == 0 and 16 <= n_b // w <= 1250]
    if not divs:
        return None
    grid = np.zeros((n_b, 8, 8), dtype=np.float64)
    grid[:, ZZ_R, ZZ_C] = blocks.astype(np.float64)
    grid *= q_mat[None, :, :]
    bx = np.einsum('nuv,xv->nux', grid, IDCT_1D)
    top_r0 = np.einsum('u,nux->nx', IDCT_1D[0], bx)
    bot_r7 = np.einsum('u,nux->nx', IDCT_1D[7], bx)
    top_zm = top_r0 - top_r0.mean(axis=1, keepdims=True)
    bot_zm = bot_r7 - bot_r7.mean(axis=1, keepdims=True)

    stride = max(1, n_b // 16000)
    scores = []
    for w in divs:
        sc = float(np.abs(bot_zm[:-w:stride] - top_zm[w::stride]).mean())
        scores.append((sc, w, n_b // w))
    scores.sort()
    best_sc, best_w, best_h = scores[0]
    if len(scores) == 1:
        # Single divisor: verify against shifted non-divisor lags!
        ctrl_lags = [lag for lag in (best_w - 3, best_w - 1, best_w + 1, best_w + 3, best_w + 7) if 8 <= lag < n_b // 2]
        ctrl = [float(np.abs(bot_zm[:-lag:stride] - top_zm[lag::stride]).mean()) for lag in ctrl_lags]
        baseline = float(np.median(ctrl)) if ctrl else best_sc
    else:
        baseline = float(np.median([s for s, _, _ in scores]))
    if baseline <= 1e-6:
        return None
    ratio = best_sc / baseline
    # Require a clear, unambiguous seam-continuity dip vs random/wrong divisors
    if ratio > 0.78:
        return None
    return best_w, best_h, ratio


def render_ac_only_image(blocks, w_blk, h_blk, q_mat=BASE_LUMA_Q * 0.25):
    """Render 100% original surviving AC DCT coefficients (with DC=0, centered at 128).

    Zero low-frequency DC values are invented; every pixel variation comes strictly
    from the exact recovered AC DCT coefficients.
    """
    grid = np.zeros((len(blocks), 8, 8), dtype=np.float64)
    grid[:, ZZ_R, ZZ_C] = blocks.astype(np.float64)
    grid *= q_mat[None, :, :]
    tmp = np.einsum('nuv,xv->nux', grid, IDCT_1D)
    spatial = np.einsum('yu,nux->nyx', IDCT_1D, tmp).reshape(h_blk, w_blk, 8, 8)
    img = spatial.transpose(0, 2, 1, 3).reshape(h_blk * 8, w_blk * 8)
    # Robust contrast scaling around neutral gray 128 without clipping original edges
    p99 = max(float(np.percentile(np.abs(img), 99.5)), 24.0)
    scale = min(1.0, 115.0 / p99)
    u8 = np.clip(np.round(128.0 + img * scale), 0, 255).astype(np.uint8)
    return u8


def estimate_dc_poisson_cg(ac_spatial, max_iter=150, tol=1e-4):
    """Pure-NumPy Conjugate Gradient 2D Poisson DC estimator from AC seam jumps.

    EXPERIMENTAL ESTIMATED LAYER: only valid when Ss == 1 (low-frequency AC 1..5 present).
    Solves L * d = b where L is the 2D 4-neighbor block-grid Laplacian + 1e-3*I.
    """
    hb, wb = ac_spatial.shape[:2]
    h_diff = (
        (1.5 * ac_spatial[:, :-1, :, 7] - 0.5 * ac_spatial[:, :-1, :, 6])
        - (1.5 * ac_spatial[:, 1:, :, 0] - 0.5 * ac_spatial[:, 1:, :, 1])
    ).mean(axis=2)
    v_diff = (
        (1.5 * ac_spatial[:-1, :, 7, :] - 0.5 * ac_spatial[:-1, :, 6, :])
        - (1.5 * ac_spatial[1:, :, 0, :] - 0.5 * ac_spatial[1:, :, 1, :])
    ).mean(axis=2)

    b = np.zeros((hb, wb), dtype=np.float64)
    b[:, :-1] -= h_diff
    b[:, 1:] += h_diff
    b[:-1, :] -= v_diff
    b[1:, :] += v_diff

    def matvec(x):
        out = 1e-3 * x
        out[:, :-1] += x[:, :-1] - x[:, 1:]
        out[:, 1:] += x[:, 1:] - x[:, :-1]
        out[:-1, :] += x[:-1, :] - x[1:, :]
        out[1:, :] += x[1:, :] - x[:-1, :]
        return out

    x = np.zeros((hb, wb), dtype=np.float64)
    r = b - matvec(x)
    p = r.copy()
    rs_old = float(np.sum(r * r))
    if rs_old < 1e-12:
        return x
    for _ in range(max_iter):
        Ap = matvec(p)
        denom = float(np.sum(p * Ap))
        if denom <= 1e-15:
            break
        alpha = rs_old / denom
        x += alpha * p
        r -= alpha * Ap
        rs_new = float(np.sum(r * r))
        if math.sqrt(rs_new) < tol * math.sqrt(float(np.sum(b * b)) + 1e-12):
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x


def reconstruct_progressive_ac(src):
    """Recover 100% original surviving AC band(s) from a Progressive JPEG (SOF2) suffix.

    Only succeeds when at least one complete Ah=0 AC scan (with intact DHT or standard AC
    table) survives after KNOWN_PREFIX and passes exact-divisor seam-continuity validation.
    Prefers luminance (component 1) with widest spectral band; combines disjoint surviving
    bands of the same component and applies exact Ah=Al_prev refinement scans if present.
    Returns (jpeg_bytes, meta_dict) or raises RecoveryError.
    """
    payload = src[:-FOOTER]
    _, _, std_tables, _, _ = std_header(85, 2)
    last_err = None
    for eoi in find_eoi_candidates(payload):
        raw_suffix = payload[KNOWN_PREFIX:eoi]
        scans = parse_surviving_scans(raw_suffix)
        if not scans:
            last_err = RecoveryError('No hay escaneos progresivos SOS intactos en el sufijo.')
            continue

        # Decode all complete Ah=0 single-component AC scans
        decoded_by_comp = {}  # cid -> list of (ss, se, al, blocks)
        refine_scans = []
        for sc in scans:
            if len(sc['comps']) != 1 or sc['ss'] < 1:
                continue
            cid, _td, ta = sc['comps'][0]
            act = sc['dhts'].get(16 + ta) or std_tables.get(16 + ta)
            if act is None:
                continue
            if sc['ah'] == 0:
                res = decode_progressive_ac_first(sc['scan_bytes'], act, sc['ss'], sc['se'], sc['al'])
                if res is not None:
                    blks, _rem = res
                    decoded_by_comp.setdefault(cid, []).append((sc['ss'], sc['se'], sc['al'], blks))
            else:
                refine_scans.append((cid, sc['ss'], sc['se'], sc['ah'], sc['al'], sc['scan_bytes'], act))

        if not decoded_by_comp:
            n_ref = sum(1 for s in scans if s['ah'] > 0)
            last_err = RecoveryError(
                f'JPEG_PROGRESIVO_SOF2: se detectaron {len(scans)} escaneos progresivos '
                f'({n_ref} de refinamiento Ah>0), pero ningún escaneo base AC (Ah=0) completo sobrevivió al prefijo cifrado.'
            )
            continue

        # Prefer luminance (cid==1) if present, else component with highest block count & widest band
        ranked_cids = sorted(
            decoded_by_comp.keys(),
            key=lambda cid: (
                1 if cid == 1 else 0,
                max(len(b) for _, _, _, b in decoded_by_comp[cid]),
                sum(se - ss + 1 for ss, se, _, _ in decoded_by_comp[cid]),
            ),
            reverse=True,
        )

        for cid in ranked_cids:
            parts = decoded_by_comp[cid]
            # Group by consistent block count (take the largest group)
            by_n = {}
            for item in parts:
                by_n.setdefault(len(item[3]), []).append(item)
            n_blk, group = max(by_n.items(), key=lambda kv: (len(kv[1]), kv[0]))
            combined = np.zeros((n_blk, 64), dtype=np.int16)
            bands = []
            al_map = {}
            for ss, se, al, blks in group:
                # Merge non-overlapping spectral ranges
                combined[:, ss:se + 1] = blks[:, ss:se + 1]
                bands.append((ss, se, al))
                for k in range(ss, se + 1):
                    al_map[k] = al

            # Apply any matching exact refinement scans (Ah == current Al on covered band)
            refined_count = 0
            for rcid, rss, rse, rah, ral, rbytes, ract in refine_scans:
                if rcid != cid:
                    continue
                if all(al_map.get(k) == rah for k in range(rss, rse + 1)):
                    upd = apply_progressive_ac_refine(combined, rbytes, ract, rss, rse, ral)
                    if upd is not None:
                        combined = upd
                        refined_count += 1
                        for k in range(rss, rse + 1):
                            al_map[k] = ral

            grid_info = infer_ac_block_grid(combined)
            if grid_info is None:
                continue
            w_blk, h_blk, ratio = grid_info
            u8 = render_ac_only_image(combined, w_blk, h_blk)
            width, height = w_blk * 8, h_blk * 8
            buf = io.BytesIO()
            Image.fromarray(u8, mode='L').save(buf, 'JPEG', quality=95, optimize=False)
            out = buf.getvalue()
            with Image.open(io.BytesIO(out), formats=['JPEG']) as im:
                im.load()
                if im.size != (width, height):
                    raise RecoveryError('Salida JPEG progresiva AC no valida.')
            band_desc = ', '.join(f'Ss={ss}..{se}(Al={al})' for ss, se, al in bands)
            comp_label = {1: 'Y (luminancia)', 2: 'Cb (croma azul)', 3: 'Cr (croma rojo)'}.get(cid, f'comp {cid}')
            return out, dict(
                ancho=width,
                alto=height,
                confianza_geometria=round(1.0 - ratio, 3),
                submuestreo='1x1 (banda AC progresiva)',
                componente_progresivo=comp_label,
                bandas_ac_originales=band_desc,
                escaneos_refinados=refined_count,
                capa_original='AC_DCT_EXACTO_SIN_DC',
                coeficientes_originales=f'AC_DCT_PROGRESIVO_EXACTO ({comp_label}: {band_desc})',
                parametros_estimados=['rejilla_bloques', 'cuantizacion_base', 'escala_contraste', 'dc_fijado_en_cero'],
                pixeles_reconstruidos='RENDERIZADO_PASA_ALTOS_AC_SOLAMENTE_SIN_DC_REAL',
                dc_inventado=False,
                perfil='JPEG progresivo (banda AC original sin DC)',
                nota=(
                    f'Banda AC original de escaneo progresivo SOF2 ({comp_label}: {band_desc}) '
                    f'decodificada sin inventar coeficientes DC (DC=0, contraste normalizado). '
                    f'Los coeficientes DC y cabeceras del prefijo cifrado no se recuperan.'
                ),
            )
        last_err = RecoveryError(
            'JPEG_PROGRESIVO_SOF2: escaneos AC sobrevivientes no validaron una geometría de rejilla consistente.'
        )
    raise last_err or RecoveryError('No se encontró escaneo progresivo AC recuperable.')


def classify_jpeg_suffix(src):
    """Evidence-grounded bitstream forensics for un-synchronizable JPEG suffixes.

    Never makes conclusive claims about unobserved DHT headers from byte statistics alone.
    Distinguishes only directly observable structural or statistical regimes:
    - JPEG_PROGRESIVO_SOLO_REFINAMIENTO: intact internal SOS markers parsed with Ah>0 and zero Ah=0
    - JPEG_SIN_ENTROPIA_VALIDA: near-zero 0xFF 0x00 stuffing and high unstuffed marker noise
      consistent with random/encrypted bytes rather than JPEG entropy coding
    - JPEG_ENTROPIA_NO_SINCRONIZADA: genuine byte-stuffed JPEG entropy observed, but
      synchronization failed (could be optimized/custom DHT, progressive final scan without SOS,
      non-standard scan layout, or unrecovered geometry — NOT conclusive proof of custom DHT)
    - JPEG_SIN_SINCRONIZACION: short or statistically ambiguous suffix
    """
    payload = src[:-FOOTER]
    try:
        eois = find_eoi_candidates(payload)
    except RecoveryError:
        return 'JPEG_SIN_EOI', {}
    raw_tail = payload[KNOWN_PREFIX:eois[0]]
    if len(raw_tail) < 64:
        return 'JPEG_SUFIJO_CORTO', dict(bytes_escaneo=len(raw_tail))

    scans = parse_surviving_scans(raw_tail)
    if scans:
        ah0 = sum(1 for s in scans if s['ah'] == 0)
        ahp = sum(1 for s in scans if s['ah'] > 0)
        if ahp > 0 and ah0 == 0:
            return 'JPEG_PROGRESIVO_SOLO_REFINAMIENTO', dict(
                escaneos_sos=len(scans), escaneos_ah_gt_0=ahp
            )

    # Measure byte-stuffing density and unstuffed marker noise on raw_tail
    parts = re.split(rb'\xff+(?!\x00).', raw_tail)
    n_markers = max(0, len(parts) - 1)
    span = max(parts, key=len) if parts else raw_tail
    if len(span) < 64:
        return 'JPEG_SIN_ENTROPIA_VALIDA', dict(bytes_escaneo=len(span), ff00_por_kb=0.0)

    ff00_count = raw_tail.count(b'\xff\x00')
    ff00_per_kb = ff00_count / (len(raw_tail) / 1024.0)
    unstuffed = span.replace(b'\xff\x00', b'\xff')
    u8 = np.frombuffer(unstuffed, dtype=np.uint8)
    bit1_pct = round(100.0 * float(np.unpackbits(u8).mean()), 2)
    hist = np.bincount(u8, minlength=256) / float(len(u8))
    entropy_b = round(-float(np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))), 4)
    stats = dict(
        bytes_escaneo=len(span),
        ff00_por_kb=round(ff00_per_kb, 2),
        porcentaje_bits_1=bit1_pct,
        entropia_bytes=entropy_b,
        marcadores_internos=n_markers,
        causa_no_concluyente=True,
    )
    # Uniform random/encrypted bytes have ~3.9 unstuffed 0xFF XX per KB and ~0.015 FF00/KB,
    # whereas smooth low-entropy JPEGs can have low FF00/KB but ZERO unstuffed markers.
    markers_per_kb = n_markers / max(len(raw_tail) / 1024.0, 1e-6)
    if (
        (ff00_per_kb < 0.25 and markers_per_kb >= 0.8 and len(raw_tail) >= 4096)
        or (markers_per_kb > 1.5 and len(span) < len(raw_tail) * 0.25)
    ):
        return 'JPEG_SIN_ENTROPIA_VALIDA', stats
    if (ff00_per_kb >= 0.5 or markers_per_kb < 0.15) and len(span) >= 512:
        return 'JPEG_ENTROPIA_NO_SINCRONIZADA', stats
    return 'JPEG_SIN_SINCRONIZACION', stats
