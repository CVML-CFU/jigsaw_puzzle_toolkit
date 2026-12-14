"""Draw a solver solution the way evaluation.py scores it: Q_pos vs Q_pos_Best.

One figure per solution:
    1. ground truth
    2. solver output: solution.txt as it is (no alignment), with the solver's anchor marked.
       This is the corrected version of the solver's final_reconstruction_*.png (see below)
    3. solution aligned on the largest piece          -> Q_pos
    4. solution aligned on the best anchor            -> Q_pos_Best (omitted if it is the largest)
   (--all-anchors: one panel per anchor instead of 3-4)

Each piece is drawn with its texture; its ground-truth outline is dashed in the same colour, and the
label gives the share of the piece that lies on its ground-truth area (what Q_pos sums, weighted by
area). The anchor of each panel is marked with a star; it is excluded from that panel's score.

Rotation: theta is counter-clockwise (PIL Image.rotate), like the compatibility (grid.py) and the
solver. The solver's own final_reconstruction_*.png rotates by -theta, so for 90/270 degrees it shows
pieces turned the wrong way: use these images to judge solutions instead.

Usage (from benchmark_repair/jigsaw_puzzle_toolkit):
    python draw_solution.py puzzle_0000080_RP_group_69 exp_20261130141451_clfbke/sol_20261130141657_hafsgp
    python draw_solution.py puzzle_0000080_RP_group_69 exp_.../sol_... --all-anchors --out figs/
evaluate.py --draw DIR draws every flagged (improvable) solution after the evaluation.
"""
import argparse
import contextlib
import io
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

import evaluate as E
from evaluation import Evaluation

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = plt.get_cmap('tab10').colors


# the solver's pixel-exact 90-degree rotation (compatibility/grid.py); override with $RL_SOLVER_NEW_CODE
SOLVER_NEW_CODE = os.environ.get('RL_SOLVER_NEW_CODE', '/home/lucap/code/RL_puzzle_solver/new_code')
_pixel_exact_rotation = None


def pixel_exact_rotation(img, degrees):
    """RL_puzzle_solver's pixel_exact_rotation (counter-clockwise, multiples of 90 deg), imported lazily."""
    global _pixel_exact_rotation
    if _pixel_exact_rotation is None:
        import sys
        if SOLVER_NEW_CODE not in sys.path:
            sys.path.append(SOLVER_NEW_CODE)
        from compatibility.grid import pixel_exact_rotation as f
        _pixel_exact_rotation = f
    return _pixel_exact_rotation(img, degrees)


def _place(ev, pid, pose, path_lists, canvas_hw, offset, exact=False):
    """RGBA image of one piece on the canvas, placed as evaluation.py does: rotate (expand) and
    paste the top-left corner at (x, y).
    exact=True: multiples of 90 deg on square canvases (polyominoes) use pixel_exact_rotation, which keeps
    the pieces on the pixel grid (PIL rotate is off by one pixel, so neighbours overlap); other angles
    still use PIL."""
    x, y, theta = pose
    img = ev._get_img(pid, path_lists)
    t = float(theta) % 360
    if exact and img.width == img.height and abs(t - 90 * round(t / 90)) < 1e-6:
        a = pixel_exact_rotation(np.array(img.convert('RGBA')), int(90 * round(t / 90)) % 360)
    else:
        a = np.array(img.rotate(theta, expand=True))
    arr = np.zeros(canvas_hw + (4,), dtype=np.uint8)
    x0, y0 = int(x) + offset, int(y) + offset
    h, w = a.shape[:2]
    ys, xs = slice(max(y0, 0), min(y0 + h, canvas_hw[0])), slice(max(x0, 0), min(x0 + w, canvas_hw[1]))
    arr[ys, xs] = a[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    return arr


def aligned_panel(ev, pieces, results, ground_truth, path_lists, anchor):
    """Poses aligned on `anchor` and per-piece overlap with the ground truth."""
    with contextlib.redirect_stdout(io.StringIO()):
        gt, res = ev.normalize_results_and_ground_truth(dict(results), dict(ground_truth), anchor)
    return gt, res


def render(ev, pieces, poses, path_lists, canvas_hw, offset):
    return {pid: _place(ev, pid, poses[pid], path_lists, canvas_hw, offset) for pid in pieces}


def draw_panel(ax, pieces, layers, gt_layers, anchor, title, weights=None):
    """Textures of `layers`, dashed outlines of `gt_layers`, overlap labels (if weights)."""
    h, w = next(iter(layers.values())).shape[:2]
    canvas = np.ones((h, w, 3))
    for pid in pieces:  # textures, alpha-composited
        a = layers[pid].astype(float) / 255
        alpha = a[..., 3:4]
        canvas = canvas * (1 - alpha) + a[..., :3] * alpha
    ax.imshow(canvas)
    score = 0.0
    for i, pid in enumerate(pieces):
        col = COLORS[i % len(COLORS)]
        m = layers[pid][..., 3] > 0
        ax.contour(m, levels=[0.5], colors=[col], linewidths=1.5)
        if gt_layers is not None:
            g = gt_layers[pid][..., 3] > 0
            ax.contour(g, levels=[0.5], colors=[col], linewidths=1.5, linestyles='--')
        yy, xx = np.nonzero(m)
        cy, cx = yy.mean(), xx.mean()
        label = E.piece_id(pid)
        if pid == anchor:
            ax.plot(cx, cy, marker='*', ms=16, color=col, mec='black')
            label = f"{label} (anchor)"
        elif gt_layers is not None and weights is not None:
            share = (m & (gt_layers[pid][..., 3] > 0)).sum() / max(1, m.sum())
            score += weights[pid] * share
            label = f"{label}: {100 * share:.0f}% on GT"
        ax.text(cx, cy + 18, label, color='black', fontsize=9, ha='center',
                bbox=dict(facecolor='white', alpha=0.75, edgecolor=col, boxstyle='round,pad=0.2'))
    ax.set_title(title, fontsize=10)
    ax.axis('off')
    # bounding box of everything drawn, used to crop all panels at the same scale
    union = np.zeros((h, w), bool)
    for d in (layers, gt_layers or {}):
        for a in d.values():
            union |= a[..., 3] > 0
    yy, xx = np.nonzero(union)
    ax._content_bbox = (xx.min(), xx.max(), yy.min(), yy.max())
    return score


def draw_solution(puzzle, sol_dir, out_path, paths=None, gt=None, all_anchors=False, title_extra=''):
    """Write the figure to out_path. Returns {'Q_pos', 'Q_pos_Best', 'best_anchor', ...}."""
    if gt is None:
        with open(paths or os.path.join(HERE, '..', 'paths.yaml')) as f:
            p = yaml.safe_load(f)
        gt = E.load_ground_truth(os.path.join(p['root_folder'], p['ground_truth'], puzzle),
                                 p.get('theta_convention', 'ccw'))
    pieces, pl = gt['pieces_names'], gt['path_lists']
    results, reason = E.load_solution(os.path.join(sol_dir, 'solution.txt'), pieces, gt.get('theta_sign', 1))
    if results is None:
        raise ValueError(f"{sol_dir}: {reason}")

    ev = Evaluation()
    with contextlib.redirect_stdout(io.StringIO()):
        q_pos, q_best = ev.evaluate(pieces, dict(results), dict(gt['ground_truth']), pl,
                                    gt['transform_matrix'], gt['puzzle_info'])[:2]
    largest, best = ev.largest_piece, ev.best_anchor
    anchors = list(pieces) if all_anchors else ([largest] if best == largest else [largest, best])

    # one canvas size for all panels, from every aligned pose
    aligned = {a: aligned_panel(ev, pieces, results, gt['ground_truth'], pl, a) for a in anchors}
    size = max(ev._get_img(pid, pl).width for pid in pieces) * 2  # rotated + margin
    extent = max(max(v[0], v[1]) for g, r in aligned.values() for d in (g, r) for v in d.values())
    offset = size // 4
    canvas_hw = (int(extent) + size + offset,) * 2

    fig, axs = plt.subplots(1, 2 + len(anchors), figsize=(4.2 * (2 + len(anchors)), 5.2))
    g0, _ = aligned[largest] if largest in aligned else aligned[anchors[0]]
    gt_layers0 = render(ev, pieces, g0, pl, canvas_hw, offset)
    draw_panel(axs[0], pieces, gt_layers0, None, None, f"ground truth ({len(pieces)} pieces)")

    # solver output, as written in solution.txt (shifted to the canvas, no rotation/alignment)
    raw = {pid: np.asarray(v, dtype=float) for pid, v in results.items()}
    mx, my = min(v[0] for v in raw.values()), min(v[1] for v in raw.values())
    raw = {pid: np.array([v[0] - mx, v[1] - my, v[2]]) for pid, v in raw.items()}
    raw_ext = max(max(v[0], v[1]) for v in raw.values())
    raw_hw = (int(raw_ext) + size + offset,) * 2
    solver_anchor_id = E.read_params(sol_dir).get('anchor_id')
    solver_anchor = next((pid for pid in pieces if E.piece_id(pid) == solver_anchor_id), None)
    thetas = ", ".join(f"{E.piece_id(pid)}:{int(raw[pid][2])}" for pid in pieces)
    draw_panel(axs[1], pieces, render(ev, pieces, raw, pl, raw_hw, offset), None, solver_anchor,
               f"solver output (theta CCW: {thetas})\n"
               f"solver anchor: {solver_anchor_id if solver_anchor_id is not None else '?'}")
    weights_cache = {}
    for ax, a in zip(axs[2:], anchors):
        g, r = aligned[a]
        weights_cache[a] = ev.calculate_pieces_weights(pieces, pl, exclude_largest_piece=True, largest_piece=a)
        name = 'Q_pos' if a == largest else ('Q_pos_Best' if a == best else 'Q_pos')
        tags = []
        if a == largest:
            tags.append('largest piece')
        if a == best:
            tags.append('best anchor')
        val = ev.q_pos_per_anchor.get(a)
        drawn = draw_panel(ax, pieces, render(ev, pieces, r, pl, canvas_hw, offset),
                           render(ev, pieces, g, pl, canvas_hw, offset), a,
                           f"aligned on piece {E.piece_id(a)} ({', '.join(tags) or 'anchor'})\n"
                           f"{name} = {val:.3f}", weights_cache[a])
        if abs(drawn - val) > 0.02:  # the drawing uses its own canvas; warn if it disagrees
            print(f"WARNING: drawn score {drawn:.3f} differs from evaluation {val:.3f} for anchor {a}")
    # same zoom for every panel: square window around each panel's content
    half = max(max(b[1] - b[0], b[3] - b[2]) for b in (a._content_bbox for a in axs)) / 2 + 20
    for a in axs:
        x0, x1, y0, y1 = a._content_bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        a.set_xlim(cx - half, cx + half)
        a.set_ylim(cy + half, cy - half)
    fig.suptitle(f"{puzzle}   {os.path.relpath(sol_dir, os.path.dirname(os.path.dirname(sol_dir)))}\n"
                 f"Q_pos {q_pos:.3f}   Q_pos_Best {q_best:.3f}   "
                 f"(solid = solution, dashed = ground truth){title_extra}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return dict(Q_pos=q_pos, Q_pos_Best=q_best, best_anchor=best, largest=largest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('puzzle')
    ap.add_argument('solution', help='exp_*/sol_* (relative to <experiments>/<puzzle>) or a full path')
    ap.add_argument('--paths', default=os.path.join(HERE, '..', 'paths.yaml'))
    ap.add_argument('--out', default='solution_figures', help='output folder (default ./solution_figures)')
    ap.add_argument('--all-anchors', action='store_true', help='one panel per anchor')
    args = ap.parse_args()
    with open(args.paths) as f:
        p = yaml.safe_load(f)
    sol_dir = args.solution if os.path.isabs(args.solution) else \
        os.path.join(p['root_folder'], p['experiments'], args.puzzle, args.solution)
    out = os.path.join(args.out, f"{args.puzzle}__{os.path.basename(os.path.normpath(sol_dir))}"
                                 f"{'__all' if args.all_anchors else ''}.png")
    r = draw_solution(args.puzzle, sol_dir, out, paths=args.paths, all_anchors=args.all_anchors)
    print(f"wrote {out}  (Q_pos {r['Q_pos']:.3f}, Q_pos_Best {r['Q_pos_Best']:.3f}, "
          f"best anchor {E.piece_id(r['best_anchor'])})")


if __name__ == '__main__':
    main()
