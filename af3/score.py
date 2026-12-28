"""CA RMSD of a predicted PDB against a reference, after Kabsch superposition, plus the chain
check every fold tool here asserts (consecutive CA about 3.8 A).

    python3 af3/score.py <predicted.pdb> [reference.pdb] [reference chain]
    python3 af3/score.py <predicted.pdb> <reference.pdb> A,D    # a complex

For a complex the predicted chains A, B, ... pair with the listed reference chains in order, one
superposition over all of them (two chains can each be right and placed wrongly), each chain
also re-fitted alone.
"""
import math
import sys

# 🔴 NUMPY WHERE THERE IS ONE, AND THE SAME ARITHMETIC BY HAND WHERE THERE IS NOT. Every Mac in this tree runs
# the system python3 from the Command Line Tools, which has no numpy and cannot be given one without installing
# into a managed interpreter - so this script raised `ModuleNotFoundError` there and took two whole gates with
# it: `metal/af2/gate.py` reported "unscored: No module named numpy" on all seven cases, and
# `metal/af3/gate.py` printed `RMSD   -` on nineteen and called every one of them MOVED, which reads as a moved
# fold rather than an absent scorer. The arrays here are a few hundred alpha carbons; Kabsch's optimal proper
# rotation is computed via Horn's 4 x 4 symmetric quaternion matrix and its leading eigenvector (`_jacobi4`).
# Same precedent as `cpp/featurise/jsnum.h`'s `__APPLE__` branch for `to_chars`.
try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def _centre(v):
    n = len(v)
    c = [sum(r[k] for r in v) / n for k in range(3)]
    return [[r[k] - c[k] for k in range(3)] for r in v]


def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _sum3_hi_lo(a, b, c):
    xs = sorted((a, b, c), key=abs, reverse=True)
    s1, e1 = _two_sum(xs[1], xs[2])
    s, e2 = _two_sum(xs[0], s1)
    return s, e1 + e2


def _jacobi4(a, diag_lo=None):
    """Largest-eigenvalue unit eigenvector of a real symmetric 4 x 4 matrix (Jacobi rotations)."""
    m = [row[:] for row in a]
    b = [a[i][i] for i in range(4)]
    z = list(diag_lo) if diag_lo is not None else [0.0, 0.0, 0.0, 0.0]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(64):
        p, q, top = -1, -1, 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                val = abs(m[i][j])
                diff = (b[j] - b[i]) + (z[j] - z[i])
                if val > 0.0 and val > 1e-15 * abs(diff) and val > top:
                    p, q, top = i, j, val
        if p < 0:
            break
        diff = (b[q] - b[p]) + (z[q] - z[p])
        if abs(m[p][q]) <= 1e-30 * abs(diff):
            t = m[p][q] / diff
        else:
            tau = diff / (2.0 * m[p][q])
            t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.hypot(1.0, tau))
        c = 1.0 / math.hypot(1.0, t)
        s = t * c
        h = t * m[p][q]
        z[p] -= h
        z[q] += h
        m[p][p] = b[p] + z[p]
        m[q][q] = b[q] + z[q]
        m[p][q] = m[q][p] = 0.0
        for k in range(4):
            if k != p and k != q:
                mkp, mkq = m[k][p], m[k][q]
                m[k][p] = m[p][k] = c * mkp - s * mkq
                m[k][q] = m[q][k] = s * mkp + c * mkq
        for k in range(4):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq
    best = 0
    for i in range(1, 4):
        if (b[i] - b[best]) + (z[i] - z[best]) > 0.0:
            best = i
    vec = [v[k][best] for k in range(4)]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0.0 else [1.0, 0.0, 0.0, 0.0]


def _quat_rot(q):
    """Proper 3 x 3 rotation matrix from unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _median(xs):
    v = sorted(xs)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _steps(order):
    return [math.dist(order[i], order[i + 1]) for i in range(len(order) - 1)]


def _is_ca_record(line):
    if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
        return False
    if line.startswith("HETATM"):
        # Accept modified residues (e.g. MSE/SEP/TPO) with standard 4-char C-alpha alignment " CA ",
        # while rejecting calcium ions (HETATM ... CA   CA ... CA).
        if line[12:16] != " CA " or line[17:20].strip() == "CA" or line[76:78].strip().upper() == "CA":
            return False
        return True
    return line[12:16].strip() == "CA"


def _chains(path):
    """Unique chain IDs in order of first CA appearance in the first model."""
    seen, order = set(), []
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not _is_ca_record(line):
                continue
            ch = line[21]
            if ch not in seen:
                seen.add(ch)
                order.append(ch)
    return order


def ca(path, chain=None):
    """{residue number (with insertion code if present): (name, xyz)} for one chain."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not _is_ca_record(line):
                continue
            if chain is None:
                chain = line[21]
            if line[21] != chain:
                continue
            number = int(line[22:26])
            ins = line[26] if len(line) > 26 else " "
            key = (number, ins) if ins != " " else number
            if key in out:
                continue          # an alternate location: the first one counts
            out[key] = (line[17:20], [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def paired(pred, ref):
    """CA pairs by aligning the two chains' residue-name sequences (a gap or a numbering jump in
    the reference shifts no residue), and the predicted chain's CAs in order."""
    import difflib
    # Stable sort keeps insertions at the same number in file order.
    def number(k):
        return k[0] if isinstance(k, tuple) else k
    pk, rk = sorted(pred, key=number), sorted(ref, key=number)
    match = difflib.SequenceMatcher(None, [pred[k][0] for k in pk], [ref[k][0] for k in rk], autojunk=False)
    pairs = [(pk[a + i], rk[b + i]) for a, b, size in match.get_matching_blocks() for i in range(size)]
    p = [pred[i][1] for i, _ in pairs]
    r = [ref[j][1] for _, j in pairs]
    return (np.array(p) if np is not None else p, np.array(r) if np is not None else r,
            [pred[k][1] for k in pk])


def kabsch_rmsd(p, q):
    if len(p) == 0 or len(p) != len(q):
        raise ValueError(f"cannot compute RMSD on mismatched or empty arrays ({len(p)} vs {len(q)})")
    if np is not None:
        p = np.asarray(p, dtype=float)
        q = np.asarray(q, dtype=float)
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError("non-finite coordinates")
        p = p - p.mean(0)
        q = q - q.mean(0)
        scale = float(max(np.abs(p).max(), np.abs(q).max()))
        if not math.isfinite(scale):
            raise ValueError("non-finite coordinates")
        if scale == 0.0:
            return 0.0
        ps = p / scale
        qs = q / scale
        u, _, vt = np.linalg.svd(ps.T @ qs)
        d = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
        r = u @ np.diag([1.0, 1.0, d]) @ vt
        return float(scale * np.sqrt(((ps @ r - qs) ** 2).sum(1).mean()))
    # Horn's unit-quaternion method (linear in H = p^T q, never forms H^T H) on unit-scaled coordinates,
    # followed by direct residual evaluation ||R p_i - q_i||^2 to avoid catastrophic cancellation and overflow.
    if not (all(math.isfinite(v) for row in p for v in row) and all(math.isfinite(v) for row in q for v in row)):
        raise ValueError("non-finite coordinates")
    p, q = _centre(p), _centre(q)
    scale = max(max(abs(v) for row in p for v in row), max(abs(v) for row in q for v in row))
    if not math.isfinite(scale):
        raise ValueError("non-finite coordinates")
    if scale == 0.0:
        return 0.0
    ps = [[v / scale for v in row] for row in p]
    qs = [[v / scale for v in row] for row in q]
    n = len(ps)
    h = [[sum(ps[t][i] * qs[t][j] for t in range(n)) for j in range(3)] for i in range(3)]
    sxx, sxy, sxz = h[0]
    syx, syy, syz = h[1]
    szx, szy, szz = h[2]
    d0, e0 = _sum3_hi_lo(sxx, syy, szz)
    d1, e1 = _sum3_hi_lo(sxx, -syy, -szz)
    d2, e2 = _sum3_hi_lo(-sxx, syy, -szz)
    d3, e3 = _sum3_hi_lo(-sxx, -syy, szz)
    kmat = [
        [d0, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, d1, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, d2, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, d3],
    ]
    rot = _quat_rot(_jacobi4(kmat, [e0, e1, e2, e3]))
    err2 = 0.0
    for t in range(n):
        pt, qt = ps[t], qs[t]
        for i in range(3):
            diff = rot[i][0] * pt[0] + rot[i][1] * pt[1] + rot[i][2] * pt[2] - qt[i]
            err2 += diff * diff
    val = err2 / n
    if not math.isfinite(val):
        raise ValueError("non-finite RMSD")
    return scale * math.sqrt(max(0.0, val))


def main():
    refChains = sys.argv[3].split(",") if len(sys.argv) > 3 else [None]
    if len(refChains) > 1:
        predChains = _chains(sys.argv[1])
        if len(predChains) < len(refChains):
            raise ValueError(f"predicted PDB has {len(predChains)} chains, fewer than {len(refChains)} requested")
        ps, rs, alone = [], [], []
        for k, rc in enumerate(refChains):
            pk, rk, order = paired(ca(sys.argv[1], predChains[k]), ca(sys.argv[2], rc))
            steps = _steps(order)
            median = f"{_median(steps):.3f}" if steps else "-"
            alone.append(f"{rc} {kabsch_rmsd(pk, rk):.3f} A over {len(pk)} (CA-CA median {median})")
            ps.append(pk); rs.append(rk)
        cat = (lambda xs: np.concatenate(xs)) if np is not None else (lambda xs: [r for x in xs for r in x])
        print(f"complex CA RMSD {kabsch_rmsd(cat(ps), cat(rs)):.3f} A over "
              f"{sum(len(x) for x in ps)}; alone: " + ", ".join(alone))
        sys.exit(0)
    p, r, chainOrder = paired(ca(sys.argv[1]), ca(sys.argv[2] if len(sys.argv) > 2 else "fixtures/6mrr-crystal.pdb",
                                                  refChains[0]))
    steps = _steps(chainOrder)
    stats = f"{_median(steps):.3f} min {min(steps):.3f} max {max(steps):.3f}" if steps else "- min - max -"
    print(f"CA RMSD {kabsch_rmsd(p, r):.3f} A over {len(p)}   CA-CA median {stats}")


if __name__ == "__main__":
    main()
