"""Tests of the grid metrics (grid_metrics.py) on real polyomino puzzles with synthetic solutions.

Usage (from benchmark_repair/jigsaw_puzzle_toolkit):
    python test_grid_metrics.py                                   # paths of ../paths_polyomino_wikiart*.yaml
    python test_grid_metrics.py --paths ../paths_polyomino_wikiart_damaged.yaml --n 20

Solutions are written in the dataset's own convention (as the solver writes them) and read back with
evaluate.load_solution, so the global-rotation test does not depend on grid_metrics' rotation formula: it rotates
the assembled image by 90 deg clockwise with image geometry, (x, y) -> (H - 1 - y, x), theta_cw -> theta_cw + 90.
"""
import argparse
import json
import os
import tempfile

import numpy as np
import yaml

from evaluate import load_ground_truth, load_solution
from grid_metrics import grid_metrics

HERE = os.path.dirname(os.path.abspath(__file__))


def raw_gt(gt_folder):
    """Ground truth in the dataset's own convention: {name: [x, y, theta]}."""
    with open(os.path.join(gt_folder, 'ground_truth.json')) as f:
        pieces = json.load(f)['pieces']
    return {p['name']: np.array([p['x'], p['y'], p['theta']], float) for p in pieces.values()}


def score(sol_raw, gt, step, tmp):
    """Write sol_raw as a solution.txt, read it back as evaluate.py does, return the grid metrics."""
    path = os.path.join(tmp, 'solution.txt')
    with open(path, 'w') as f:
        for name, (x, y, t) in sol_raw.items():
            f.write(f"{name} {x:.1f} {y:.1f} {t % 360:.1f}\n")
    results, reason = load_solution(path, gt['pieces_names'], gt['theta_sign'])
    assert results is not None, reason
    return grid_metrics(gt['pieces_names'], results, gt['ground_truth'], gt['adjacent_pairs'], step,
                        ref_anchor=gt['pieces_names'][0])


def rotate_cw_90(sol, H, k=1):
    """Rotate the whole assembly k times by 90 deg clockwise around the image, as np.rot90(img, -k)."""
    out = dict(sol)
    for _ in range(k):
        out = {n: np.array([H - 1 - y, x, t + 90]) for n, (x, y, t) in out.items()}
    return out


def check_puzzle(gt_folder, convention, step, rng):
    gt = load_ground_truth(gt_folder, convention)
    raw = raw_gt(gt_folder)
    names, pairs = gt['pieces_names'], gt['adjacent_pairs']
    n, H = len(names), gt['puzzle_info']['puzzle_image_size'][0]
    assert pairs, f"no adjacency in {gt_folder}"
    # ground-truth poses lie on the cell lattice: cell centres at step/2 - 0.5 + k * step (15, 46, ...)
    xy = np.array([raw[p][:2] for p in names])
    assert np.allclose(np.mod(xy - (step // 2), step), 0), "ground truth not on the grid"
    # every piece has a neighbour (the pieces are connected, also in the damaged dataset)
    assert set(np.ravel(pairs)) == set(range(n)), "a piece without neighbours"

    with tempfile.TemporaryDirectory() as tmp:
        def expect(sol, label, **want):
            m = score(sol, gt, step, tmp)
            for k, v in want.items():
                assert np.isclose(m[k], v), f"{label}: {k} = {m[k]}, expected {v}"

        expect(raw, 'ground truth', PA=1, AA=1, AA_best=1, SRA=1)
        for k in (1, 2, 3):
            shift = np.array([step * rng.integers(-5, 6), step * rng.integers(-5, 6), 0])
            sol = {p: v + shift for p, v in rotate_cw_90(raw, H, k).items()}
            expect(sol, f'global rotation {90 * k} + shift', PA=1, AA=1, AA_best=1, SRA=1)

        # one piece rotated in place: it loses all its pairs
        i = int(rng.integers(n))
        sol = {p: v.copy() for p, v in raw.items()}
        sol[names[i]][2] += 90
        deg = sum(i in pr for pr in pairs)
        expect(sol, 'one piece rotated', PA=0, AA_best=(n - 2) / (n - 1), SRA=1 - deg / len(pairs))

        # a random subset moved far away (rigidly): two correct sub-assemblies
        S = set(rng.choice(n, size=max(1, n // 3), replace=False).tolist())
        sol = {p: v + (np.array([10 * H, 0, 0]) if j in S else 0) for j, (p, v) in
               enumerate((p, raw[p]) for p in names)}
        kept = sum((a in S) == (b in S) for a, b in pairs)
        expect(sol, 'subset moved', PA=0, AA=((len(S) if 0 in S else n - len(S)) - 1) / (n - 1),  # ref anchor = piece 0
               AA_best=(max(len(S), n - len(S)) - 1) / (n - 1),
               SRA=kept / len(pairs))

        # the same, with the moved subset also rotated rigidly around the image (still two rigid blocks)
        moved = rotate_cw_90({p: raw[p] for j, p in enumerate(names) if j in S}, H, 1)
        sol = {p: (moved[p] + np.array([10 * H, 0, 0]) if j in S else raw[p]) for j, p in enumerate(names)}
        expect(sol, 'subset moved + rotated', PA=0, AA_best=(max(len(S), n - len(S)) - 1) / (n - 1), SRA=kept / len(pairs))
    return n, len(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--paths', nargs='*', default=[os.path.join(HERE, '..', f) for f in
                    ('paths_polyomino_wikiart.yaml', 'paths_polyomino_wikiart_damaged.yaml')])
    ap.add_argument('--n', type=int, default=10, help='puzzles per dataset')
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for paths_file in args.paths:
        with open(paths_file) as f:
            paths = yaml.safe_load(f)
        root = os.path.join(paths['root_folder'], paths['ground_truth'])
        puzzles = sorted(os.listdir(root))
        for p in rng.choice(puzzles, size=min(args.n, len(puzzles)), replace=False):
            n, n_pairs = check_puzzle(os.path.join(root, p), paths.get('theta_convention', 'ccw'),
                                      paths.get('grid_step', 31), rng)
            print(f"ok  {os.path.basename(paths_file)}  {p}  ({n} pieces, {n_pairs} pairs)")
    print("all tests passed")


if __name__ == '__main__':
    main()
