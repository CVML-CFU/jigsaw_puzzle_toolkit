"""GAP-style metrics (PA, AA, SRA) for puzzles on a regular grid with discrete poses (polyomino-wikiart).

Adapted from the GAP benchmark (Shahar, Elkin, Ben-Shahar, "The Missing GAP", CVPR 2026, arXiv 2605.12077;
reference code: evaluate_gap.py in https://huggingface.co/datasets/Ofirish/GAP). GAP scores permutations of
a g x g grid in a fixed frame without rotations. Here a solution is (x, y, theta) per piece, there can be more cells
than pieces, pieces rotate by multiples of 90 deg, and the frame of the solution is arbitrary. So every metric
is computed after a rigid alignment (rotation + translation) of the solution onto the ground truth:

  correct under anchor a: map the solution with the rigid transform G_a that puts piece a exactly on its ground
      truth pose. Piece i is correct when G_a(pose_i) falls in the right cell (|dx|, |dy| < step / 2) with the
      right rotation (|d theta| < 45 deg, wrapped).

  PA      1 if all pieces are correct under some anchor (then under every anchor), else 0.
  AA      fraction of the other pieces (the anchor is excluded, it is always correct after the alignment, as
          in Q_pos) correct under the reference anchor (evaluate.py: the anchor of Q_pos): (k - 1) / (n - 1).
  AA_best maximum of AA over all anchors: the largest rigidly consistent sub-assembly (cf. Q_pos_Best).
  SRA     fraction of ground-truth adjacent pairs (a, b) whose relative pose (offset + relative rotation) is
          preserved, i.e. b is correct under a's alignment and vice versa. Needs no anchor at all. GAP counts
          each pair in both directions; counting unordered pairs once gives the same ratio.

Poses are those returned by evaluate.load_ground_truth / load_solution: theta is CCW (PIL Image.rotate) in image
coordinates with y pointing down. Adjacent pairs come from ground_truth.json -> 'adjacency' (pairs of keys of
'pieces', restricted to the pieces that are present in damaged puzzles).
"""
import numpy as np

ROT_TOL = 45.0  # deg; rotations are multiples of 90, so anything closer than 45 is the same rotation


def rotate_ccw(v, deg):
    """Rotate vectors v (..., 2) = (dx, dy), y down, counter-clockwise on screen (as PIL Image.rotate) by deg."""
    t = np.deg2rad(deg)
    c, s = np.cos(t)[..., None], np.sin(t)[..., None]
    dx, dy = v[..., 0:1], v[..., 1:2]
    return np.concatenate([dx * c + dy * s, -dx * s + dy * c], axis=-1)


def wrapped_deg(d):
    d = np.mod(d, 360.0)
    return np.minimum(d, 360.0 - d)


def correct_matrix(pieces_names, results, ground_truth, step):
    """ok[a, i] = piece i is correct when the solution is aligned on anchor a (ok[a, a] is always True)."""
    pred = np.array([results[p] for p in pieces_names], dtype=float)       # (n, 3): x, y, theta
    gt = np.array([ground_truth[p] for p in pieces_names], dtype=float)
    d_theta = gt[:, 2] - pred[:, 2]                                         # (n,) rotation of G_a
    rel = pred[None, :, :2] - pred[:, None, :2]                             # (a, i, 2)
    mapped = rotate_ccw(rel, d_theta[:, None]) + gt[:, None, :2]            # G_a(position of i)
    pos_ok = (np.abs(mapped - gt[None, :, :2]) < step / 2).all(axis=-1)
    rot_ok = wrapped_deg(pred[None, :, 2] + d_theta[:, None] - gt[None, :, 2]) < ROT_TOL
    return pos_ok & rot_ok


def adjacent_pairs(ground_truth_json, pieces_names):
    """Ground-truth adjacent pairs as index pairs into pieces_names (None if the dataset has no adjacency)."""
    adjacency = ground_truth_json.get('adjacency')
    if adjacency is None:
        return None
    key_to_name = {k: p['name'] for k, p in ground_truth_json['pieces'].items()
                   if isinstance(p, dict) and 'name' in p}
    index = {name: i for i, name in enumerate(pieces_names)}
    pairs = set()
    for a, b in adjacency:
        ia, ib = index.get(key_to_name.get(str(a))), index.get(key_to_name.get(str(b)))
        if ia is None or ib is None:
            raise ValueError(f"adjacency pair {(a, b)} refers to a piece that is not in the puzzle")
        if ia != ib:
            pairs.add((min(ia, ib), max(ia, ib)))
    return sorted(pairs)


def grid_metrics(pieces_names, results, ground_truth, pairs, step, ref_anchor=None):
    """PA, AA, AA_best, SRA of one solution. ref_anchor: piece name for AA (None -> AA is NaN)."""
    n = len(pieces_names)
    ok = correct_matrix(pieces_names, results, ground_truth, step)
    per_anchor = ok.sum(axis=1)
    best = int(np.argmax(per_anchor))
    others = (per_anchor - 1) / (n - 1) if n > 1 else np.full(n, np.nan)   # anchor excluded
    out = {
        'PA': float(per_anchor[best] == n),
        'AA': float(others[pieces_names.index(ref_anchor)]) if ref_anchor in pieces_names else np.nan,
        'AA_best': float(others[best]),
        'AA_best_anchor': pieces_names[best],
        'SRA': np.nan,
        'n_pairs': 0,
    }
    if pairs:
        a, b = np.array(pairs).T
        out['SRA'] = float((ok[a, b] & ok[b, a]).mean())
        out['n_pairs'] = len(pairs)
    return out
