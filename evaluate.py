"""Evaluate puzzle solutions.

Reads the dataset location from benchmark_repair/paths.yaml and evaluates every
    <root>/<experiments>/<puzzle>/exp_*/sol_*/solution.txt
against
    <root>/<ground_truth>/<puzzle>/ground_truth.json   (+ puzzle_info.json, images/)

Puzzles: those listed in --set (e.g. ../test_v2.txt), or every puzzle folder in <experiments>.

--benchmark (requires --set) keeps one solution per puzzle: the latest one (by solution date) that
passes the filters and evaluates without errors. Puzzles of the set without a solution are reported
as missing, and the overall statistics are written to <out>_stats.txt / <out>_stats.csv.

Filters (--since, --until, --cm, --agg, --pad-model, --exp) select which solutions are considered,
with or without --benchmark.

Margin for improvement: a solution is flagged (column `improvable`) when
Q_pos_Best - Q_pos >= --gap (default 0.2): a large part of the puzzle is assembled correctly
around some piece, but not placed correctly with respect to the anchor. Flagged solutions are
listed at the end (and in the stats file with --benchmark).

Grid metrics (--grid-metrics, for polyomino datasets with discrete poses on a grid of --grid-step px, default
`grid_step` in the paths yaml or 31): PA (puzzle solved), AA (fraction of pieces in place after aligning on the
Q_pos anchor, anchor excluded), AA_best (best anchor), SRA (fraction of ground-truth adjacent pairs whose relative pose is kept),
adapted from the GAP benchmark, see grid_metrics.py. --no-image-metrics skips Q_pos, RMSE, ... (much faster).

Solutions that are missing, in the old format (no piece names in the first column) or that
fail during evaluation are skipped and listed at the end (and in *_skipped.csv).

Output: <root>/evaluation_<set>_<YYYYmmdd_HHMMSS>.csv (benchmark_<set>_... with --benchmark), or --out.

Usage (from benchmark_repair/jigsaw_puzzle_toolkit):
    python evaluate.py --set ../test_v2.txt
    python evaluate.py --set ../test_v2.txt --benchmark
    python evaluate.py --set ../test_v2.txt --benchmark --cm PAD --since 2025-09-01
    python evaluate.py --paths ../paths_polyomino_wikiart.yaml --set <split.txt> --benchmark --grid-metrics
"""
import argparse
import json
import os
import re
import sys
import traceback
from datetime import datetime

import natsort
import numpy as np
import pandas as pd
import yaml

from evaluation import Evaluation
from grid_metrics import adjacent_pairs, grid_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURE_SHORT = {'pairwise_alignment_discriminator': 'PAD', 'lines': 'lines', 'motives': 'motives',
                 'oracle': 'oracle', 'shape': 'shape'}
GRID_METRICS = ['PA', 'AA', 'AA_best', 'SRA']
METRICS = GRID_METRICS + ['Q_pos', 'Q_pos_Best', 'RMSE (r)', 'Geodesic R (deg)', 'Geodesic RMSE (r)',
           'RMSE (t / ReLAB)', 'RMSE (t / px)', 'RMSE (t / mm)']
DATE_FMT = '%Y-%m-%d %H:%M:%S'


def solution_date(sol_folder, sol_path):
    """Creation date of the solution: the timestamp in the folder name (sol_YYYYmmddHHMMSS_xxxxxx),
    otherwise the modification time of solution.txt (Linux/sftp give no real creation time)."""
    parts = sol_folder.split('_')
    if len(parts) >= 2:
        try:
            return datetime.strptime(parts[1], '%Y%m%d%H%M%S').strftime(DATE_FMT), 'folder name'
        except ValueError:
            pass
    return datetime.fromtimestamp(os.path.getmtime(sol_path)).strftime(DATE_FMT), 'file time'


def read_params(sol_dir):
    """Settings of the run, from solution_output_params.yaml (missing keys -> None)."""
    p_path = os.path.join(sol_dir, 'solution_output_params.yaml')
    if not os.path.exists(p_path):
        return {}
    with open(p_path, 'r') as yf:
        params = yaml.safe_load(yf) or {}
    solver = params.get('solver', {}) or {}
    grid = params.get('grid_params', {}) or {}
    feats = params.get('features', {}) or {}
    anchor = solver.get('anchor_index', solver.get('anchor_idx'))
    if anchor is None:
        anchor = ((params.get('input_params') or {}).get('solver') or {}).get('anchor_index')
    pad_model = None
    try:
        pad = params['input_params']['compatibility']['features']['pairwise_alignment_discriminator']
        if pad.get('enabled'):
            pad_model = os.path.basename(os.path.normpath(pad['trained_model_folder']))
    except (KeyError, TypeError, AttributeError):
        pass
    return {
        # CM = which compatibility features were used, Agg = how they were aggregated
        'CM': '+'.join(FEATURE_SHORT.get(k, k) for k, v in feats.items() if v) or None,
        'Agg': (params.get('aggregation') or {}).get('method'),
        'PAD_model': pad_model,
        'P_init': (solver.get('grid') or {}).get('method'),
        'anchor_id': anchor,
        'T_max': solver.get('T_max'),
        'xy_num_points': grid.get('xy_num_points'),
        'theta_num_points': grid.get('theta_num_points'),
        'without_rotations': solver.get('no_rotations'),
    }


def load_solution(sol_path, pieces_names, theta_sign=1):
    """solution.txt rows: <piece name> x y theta [prob]. Returns (results, None) or (None, reason).
    theta_sign=-1 converts a clockwise dataset convention to the CCW one used here (see load_ground_truth)."""
    solution = np.loadtxt(sol_path, dtype=str, ndmin=2)
    if solution.shape[1] < 4:
        return None, f'only {solution.shape[1]} columns'
    names = list(solution[:, 0])
    if not set(names) <= set(pieces_names):
        return None, 'old format (no piece names in the first column)'
    if len(names) != len(pieces_names):
        return None, f'{len(names)} pieces in the solution, {len(pieces_names)} in the puzzle'
    try:
        res = {row[0]: row[1:4].astype(float) for row in solution}
    except ValueError:
        return None, 'non-numeric x/y/theta'
    if theta_sign < 0:
        for v in res.values():
            v[2] = (-v[2]) % 360
    return res, None


def load_ground_truth(gt_folder, theta_convention='ccw'):
    """Ground truth and puzzle data of one puzzle (loaded once per puzzle).

    theta_convention (paths yaml key `theta_convention`): evaluation.py works with theta = CCW rotation
    to apply to the stored piece (RePAIR). polyomino-wikiart stores pieces already rotated by theta, so
    its theta (and the solver's output on it) is the CW rotation to apply: 'cw' converts both the ground
    truth and the solutions (load_solution with gt['theta_sign']) with theta -> -theta. Positions are
    unaffected. Checked on solver runs whose relative rotations are all correct but whose global
    rotation is 90 deg: Q_pos 0 with 'ccw', ~1 with 'cw'."""
    if theta_convention not in ('ccw', 'cw'):
        raise ValueError(f"theta_convention must be 'ccw' or 'cw', got {theta_convention!r}")
    theta_sign = -1 if theta_convention == 'cw' else 1
    with open(os.path.join(gt_folder, 'ground_truth.json'), 'r') as jgtp:
        ground_truth_json = json.load(jgtp)
    with open(os.path.join(gt_folder, 'puzzle_info.json'), 'r') as jpi:
        puzzle_info = json.load(jpi)
    pieces_fn = natsort.natsorted(f for f in os.listdir(os.path.join(gt_folder, 'images')) if f.endswith('.png'))
    pieces_names = [piece_n[:-4] for piece_n in pieces_fn]
    # GT entries are keyed by index; match them by their 'name' (polyomino: piece_000 -> key '0'),
    # falling back to the RePAIR rule (image 0_RPf_00838 -> key '0').
    by_name = {p['name']: p for p in ground_truth_json['pieces'].values() if isinstance(p, dict) and 'name' in p}
    ground_truth = {}
    for pid in pieces_names:
        gt_piece = by_name.get(pid) or ground_truth_json['pieces'][pid.split("_")[0]]
        ground_truth[pid] = np.asarray([gt_piece['x'], gt_piece['y'], (theta_sign * gt_piece['theta']) % 360])
    return dict(
        pieces_names=pieces_names,
        path_lists={pid: os.path.join(gt_folder, 'images', f"{pid}.png") for pid in pieces_names},
        ground_truth=ground_truth,
        transform_matrix=ground_truth_json.get('transform'),   # absent for synthetic puzzles (no mm scale)
        puzzle_info=puzzle_info,
        theta_sign=theta_sign,
        adjacent_pairs=adjacent_pairs(ground_truth_json, pieces_names),   # None without 'adjacency' (RePAIR)
    )


def collect_candidates(puzzle_folder, puzzle, skipped):
    """All exp_*/sol_* folders of a puzzle with a solution.txt, with their date and params."""
    candidates = []
    for experiment_run in natsort.natsorted(os.listdir(puzzle_folder)):
        run_path = os.path.join(puzzle_folder, experiment_run)
        if not os.path.isdir(run_path):
            continue
        for solution_folder in natsort.natsorted(os.listdir(run_path)):
            sol_dir = os.path.join(run_path, solution_folder)
            if not (solution_folder.startswith('sol') and os.path.isdir(sol_dir)):
                continue
            where = dict(puzzle=puzzle, exp=experiment_run, sol=solution_folder)
            sol_path = os.path.join(sol_dir, 'solution.txt')
            if not os.path.exists(sol_path):
                skipped.append(dict(where, reason='no solution.txt'))
                continue
            date, date_source = solution_date(solution_folder, sol_path)
            candidates.append(dict(where=where, sol_dir=sol_dir, sol_path=sol_path, date=date,
                                   date_source=date_source, params=read_params(sol_dir)))
    return candidates


def parse_date(s):
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%d'):
        try:
            return datetime.strptime(s, fmt).strftime(DATE_FMT)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"bad date '{s}' (use YYYY-mm-dd[ HH:MM[:SS]])")


def passes_filters(c, args):
    p = c['params']
    if args.since and c['date'] < args.since:
        return False
    if args.until and c['date'] > args.until:
        return False
    if args.cm is not None and p.get('CM') != args.cm:
        return False
    if args.agg is not None and p.get('Agg') != args.agg:
        return False
    if args.pad_model is not None and p.get('PAD_model') != args.pad_model:
        return False
    if args.exp is not None and args.exp not in c['where']['exp']:
        return False
    return True


def piece_id(name):
    """Index of a piece as the solver's anchor_index uses it: the number before the first '_'
    in the image name (0_RPf_00838 -> 0), or after 'piece_' (polyomino: piece_007 -> 7)."""
    m = re.match(r'^(?:piece_)?(\d+)', str(name))
    return int(m.group(1)) if m else None


def evaluate_solution(c, gt, grid_step=None, image_metrics=True):
    """Evaluate one candidate. Returns (row, None) or (None, reason).
    grid_step: cell size in px to compute the grid metrics (PA, AA, AA_best, SRA), None to skip them.
    image_metrics: compute Q_pos, Q_pos_Best, RMSE, geodesic errors (evaluation.py)."""
    where = c['where']
    results, reason = load_solution(c['sol_path'], gt['pieces_names'], gt.get('theta_sign', 1))
    if results is None:
        return None, reason
    print("#" * 50)
    print(f"Evaluating run {where['exp']}, sol {where['sol']} on {where['puzzle']}")
    ev = Evaluation()
    row = {**where, 'date': c['date'], 'date_source': c['date_source']}
    if image_metrics:
        try:
            (q_pos, q_pos_best, rmse_rot, geodesic_r, rmse_t_rl, rmse_t_px,
             rmse_t_mm) = ev.evaluate(gt['pieces_names'], results, gt['ground_truth'], gt['path_lists'],
                                      gt['transform_matrix'], gt['puzzle_info'])
        except Exception as e:  # keep going, report at the end
            traceback.print_exc()
            return None, f'evaluation error: {type(e).__name__}: {e}'
        best_id = piece_id(ev.best_anchor)
        per_anchor = " ".join(f"{piece_id(k)}:{v:.3f}" for k, v in ev.q_pos_per_anchor.items())
        print(f"Q_pos: {q_pos:.03f} (anchor {piece_id(ev.largest_piece)})   "
              f"Q_pos_Best: {q_pos_best:.03f} (anchor {best_id} = {ev.best_anchor})")
        print(f"Q_pos per anchor: {per_anchor}")
        print(f"RMSE_rot: {rmse_rot:.03f}   Geodesic R: {geodesic_r:.03f} deg   Geodesic RMSE: {ev.geodesic_rmse:.03f} deg")
        print(f"RMSE_t (RL / px / mm): {rmse_t_rl:.03f} / {rmse_t_px:.03f} / {rmse_t_mm:.03f}")
        row.update({
            'Q_pos': q_pos, 'Q_pos_Best': q_pos_best, 'Q_gap': q_pos_best - q_pos,
            'best_anchor_id': best_id, 'best_anchor': ev.best_anchor,
            'largest_id': piece_id(ev.largest_piece), 'Q_pos_per_anchor': per_anchor,
            'RMSE (r)': rmse_rot, 'Geodesic R (deg)': geodesic_r, 'Geodesic RMSE (r)': ev.geodesic_rmse,
            'RMSE (t / ReLAB)': rmse_t_rl, 'RMSE (t / px)': rmse_t_px, 'RMSE (t / mm)': rmse_t_mm,
        })
    if grid_step:
        # same reference anchor as Q_pos: the largest piece
        if 'largest_piece' not in gt:
            gt['largest_piece'] = ev.largest_piece or ev.find_largest_fragment(gt['pieces_names'], gt['path_lists'])
        g = grid_metrics(gt['pieces_names'], results, gt['ground_truth'], gt['adjacent_pairs'], grid_step,
                         ref_anchor=gt['largest_piece'])
        print(f"PA: {g['PA']:.0f}   AA: {g['AA']:.03f} (anchor {piece_id(gt['largest_piece'])})   "
              f"AA_best: {g['AA_best']:.03f} (anchor {piece_id(g['AA_best_anchor'])})   "
              f"SRA: {g['SRA']:.03f} ({g['n_pairs']} adjacent pairs)")
        row.update({'PA': g['PA'], 'AA': g['AA'], 'AA_best': g['AA_best'],
                    'AA_best_anchor_id': piece_id(g['AA_best_anchor']), 'SRA': g['SRA'], 'n_pairs': g['n_pairs']})
    params = c['params']
    print(f"date: {c['date']}   " + "   ".join(f"{k}: {v}" for k, v in params.items()))
    row.update({**params, 'scaling_factor': gt['puzzle_info'].get('rescaling_factor')})
    return row, None


def improvable_lines(eval_df, gap):
    """One line per flagged solution (Q_pos_Best - Q_pos >= gap), largest gap first."""
    if not len(eval_df) or 'improvable' not in eval_df:
        return []
    flagged = eval_df[eval_df['improvable']].sort_values('Q_gap', ascending=False)
    return [f"  {r.puzzle}  Q_pos {r.Q_pos:.3f}  Q_pos_Best {r.Q_pos_Best:.3f}  gap {r.Q_gap:.3f}"
            f"  best anchor {r.best_anchor_id} (run used {getattr(r, 'anchor_id', None)})"
            f"  ({r.exp}/{r.sol})" for r in flagged.itertuples()]


SIZE_CLASSES = ['XS', 'S', 'M', 'L', 'XL']
# polyomino-wikiart benchmark metrics; RMSE (t) is in puzzle pixels (1 polyomino cell = 31 px).
POLYOMINO_METRICS = GRID_METRICS + ['Q_pos', 'Q_pos_Best', 'Geodesic R (deg)', 'Geodesic RMSE (r)', 'RMSE (r)', 'RMSE (t / px)']


def size_class_stats(eval_df):
    """Mean metrics per polyomino size class (puzzle names end in __XS ... __XL); None for other datasets."""
    if not len(eval_df):
        return None
    size = eval_df['puzzle'].str.extract(r'__(XS|S|M|L|XL)$')[0]
    if size.isna().all():
        return None
    cols = [c for c in POLYOMINO_METRICS if c in eval_df]
    g = eval_df.assign(size_class=size).groupby('size_class')
    out = g[cols].mean()
    out.insert(0, 'n', g.size())
    return out.reindex([c for c in SIZE_CLASSES if c in out.index])


def write_stats(eval_df, out, args, n_set, missing):
    """Overall statistics of the benchmark: <out>_stats.csv (table) and <out>_stats.txt (report)."""
    stem = os.path.splitext(out)[0]
    metrics = [m for m in METRICS if m in eval_df and eval_df[m].notna().any()]  # mm is undefined without a physical scale
    stats = eval_df[metrics].agg(['mean', 'std', 'median', 'min', 'max']).T if len(eval_df) else pd.DataFrame()
    stats.to_csv(stem + '_stats.csv')
    filters = {k: getattr(args, k) for k in ('since', 'until', 'cm', 'agg', 'pad_model', 'exp')
               if getattr(args, k) is not None}
    lines = [
        f"benchmark on {args.set}   ({datetime.now().strftime(DATE_FMT)})",
        f"filters: {filters if filters else 'none'}",
        f"coverage: {len(eval_df)} / {n_set} puzzles evaluated",
    ]
    if 'PA' in eval_df:
        lines.append(f"solved (PA = 1): {int(eval_df['PA'].sum())} / {len(eval_df)} evaluated puzzles")
    if missing:
        lines.append(f"missing ({len(missing)}):")
        lines += [f"  {m['puzzle']}: {m['reason']}" for m in missing]
    flagged = improvable_lines(eval_df, args.gap)
    if flagged:
        lines.append(f"margin for improvement, Q_pos_Best - Q_pos >= {args.gap} ({len(flagged)}):")
        lines += flagged
    lines += ["", "statistics:", stats.to_string(float_format=lambda v: f"{v:.4f}") if len(stats) else "  (none)"]
    by_size = size_class_stats(eval_df)
    if by_size is not None:
        by_size.to_csv(stem + '_stats_by_size.csv')
        lines += ["", "mean per size class (polyomino-wikiart):",
                  by_size.to_string(float_format=lambda v: f"{v:.4f}")]
    if len(eval_df):
        lines += ["", "settings of the selected solutions:"]
        cols = [k for k in ('CM', 'Agg', 'PAD_model', 'P_init', 'T_max', 'without_rotations') if k in eval_df]
        if cols:
            counts = eval_df[cols].astype(str).value_counts()
            lines += ["  " + l for l in counts.to_string().splitlines()]
        lines += ["", "selected solutions:",
                  eval_df[['puzzle', 'exp', 'sol', 'date']].to_string(index=False)]
    text = "\n".join(lines)
    with open(stem + '_stats.txt', 'w') as f:
        f.write(text + "\n")
    print("\n" + "=" * 50 + "\n" + text)
    print(f"\nwrote {stem}_stats.txt and {stem}_stats.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--paths', default=os.path.join(HERE, '..', 'paths.yaml'))
    ap.add_argument('--set', '--split', dest='set', default=None,
                    help='txt file with the puzzles to evaluate (default: all puzzles in the experiments folder)')
    ap.add_argument('--benchmark', action='store_true',
                    help='one solution per puzzle of --set (the latest), warn about missing ones, write stats')
    ap.add_argument('--since', type=parse_date, default=None, help='only solutions from this date (YYYY-mm-dd[ HH:MM])')
    ap.add_argument('--until', type=parse_date, default=None, help='only solutions up to this date')
    ap.add_argument('--cm', default=None, help="only this CM (e.g. PAD, oracle, shape, alignment_scorer)")
    ap.add_argument('--agg', default=None, help='only this aggregation method')
    ap.add_argument('--pad-model', default=None, help='only this PAD model (e.g. v4_fast_224)')
    ap.add_argument('--exp', default=None, help='only experiment folders containing this string')
    ap.add_argument('--gap', type=float, default=0.2,
                    help='flag solutions with Q_pos_Best - Q_pos >= GAP as improvable (default 0.2)')
    ap.add_argument('--draw', default=None, metavar='DIR',
                    help='draw the flagged (improvable) solutions into DIR (see draw_solution.py)')
    ap.add_argument('--draw-all', action='store_true', help='with --draw: draw every evaluated solution')
    ap.add_argument('--grid-metrics', action='store_true',
                    help='compute PA, AA, AA_best, SRA (grid datasets with discrete poses, e.g. polyomino-wikiart)')
    ap.add_argument('--grid-step', type=float, default=None,
                    help='grid cell size in px for --grid-metrics (default: grid_step in the paths yaml, else 31)')
    ap.add_argument('--no-image-metrics', action='store_true',
                    help='skip Q_pos, RMSE, ... (much faster; requires --grid-metrics)')
    ap.add_argument('--out', default=None, help='output csv (default <root>/evaluation_<set>_<timestamp>.csv)')
    args = ap.parse_args()
    if args.benchmark and not args.set:
        ap.error('--benchmark requires --set (the list of puzzles to benchmark on)')
    if args.no_image_metrics and not args.grid_metrics:
        ap.error('--no-image-metrics requires --grid-metrics (otherwise there is nothing to compute)')

    with open(args.paths, 'r') as f:
        paths = yaml.safe_load(f)
    data_dir = paths['root_folder']
    theta_convention = paths.get('theta_convention', 'ccw')   # 'cw' for polyomino-wikiart (see load_ground_truth)
    print(f"theta convention of the dataset: {theta_convention}")
    grid_step = None
    if args.grid_metrics:
        grid_step = args.grid_step or paths.get('grid_step', 31)
        print(f"grid metrics on, cell size {grid_step} px")
    experiments_folder = os.path.join(data_dir, paths['experiments'])
    preprocessing_folder = os.path.join(data_dir, paths['ground_truth'])
    if args.set:
        puzzles = list(np.loadtxt(args.set, dtype=str, ndmin=1))
        print(f"{len(puzzles)} puzzles from {args.set}")
    else:
        puzzles = natsort.natsorted(d for d in os.listdir(experiments_folder)
                                    if os.path.isdir(os.path.join(experiments_folder, d)))
        print(f"{len(puzzles)} puzzles found in the experiments folder")
    print(f"experiments: {experiments_folder}\n")

    rows, skipped, missing = [], [], []
    for puzzle in puzzles:
        puzzle_folder = os.path.join(experiments_folder, puzzle)
        if not os.path.isdir(puzzle_folder):
            print(f"WARNING: {puzzle}: no experiments folder")
            skipped.append(dict(puzzle=puzzle, exp=None, sol=None, reason='no experiments folder'))
            missing.append(dict(puzzle=puzzle, reason='no experiments folder'))
            continue

        candidates = collect_candidates(puzzle_folder, puzzle, skipped)
        n_all = len(candidates)
        candidates = [c for c in candidates if passes_filters(c, args)]
        n_filtered = n_all - len(candidates)
        if not candidates:
            reason = f'no solution passing the filters ({n_all} found)' if n_all else 'no solutions'
            print(f"WARNING: {puzzle}: {reason}")
            missing.append(dict(puzzle=puzzle, reason=reason))
            continue

        gt = load_ground_truth(os.path.join(preprocessing_folder, puzzle), theta_convention)
        if grid_step and gt['adjacent_pairs'] is None:
            print(f"WARNING: {puzzle}: no 'adjacency' in ground_truth.json, SRA will be NaN")
        if args.benchmark:
            candidates.sort(key=lambda c: c['date'], reverse=True)  # newest first
        n_sol = 0
        for i, c in enumerate(candidates):
            row, reason = evaluate_solution(c, gt, grid_step, image_metrics=not args.no_image_metrics)
            if row is None:
                skipped.append(dict(c['where'], reason=reason))
                continue
            rows.append(row)
            n_sol += 1
            if args.benchmark:
                if i > 0:
                    print(f"NOTE: {puzzle}: the {i} most recent solution(s) could not be evaluated, "
                          f"using {c['where']['exp']}/{c['where']['sol']} ({c['date']})")
                break
        if args.benchmark and n_sol == 0:
            print(f"WARNING: {puzzle}: none of the {len(candidates)} solutions could be evaluated")
            missing.append(dict(puzzle=puzzle, reason=f'none of the {len(candidates)} solutions could be evaluated'))
        print(f"{puzzle}: {n_sol} solutions evaluated" + (f" ({n_filtered} filtered out)" if n_filtered else ""))

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    set_tag = os.path.splitext(os.path.basename(args.set))[0] if args.set else 'all'
    prefix = 'benchmark' if args.benchmark else 'evaluation'
    out = args.out or os.path.join(data_dir, f'{prefix}_{set_tag}_{timestamp}.csv')
    eval_df = pd.DataFrame(rows)
    if 'Q_gap' in eval_df:
        eval_df['improvable'] = eval_df['Q_gap'] >= args.gap
    eval_df.to_csv(out)
    # second copy for Google Sheets with an Italian (or other decimal-comma) locale:
    # tab separated, decimal comma, so numbers are read as numbers and columns don't get split
    out_sheets = os.path.splitext(out)[0] + '_gsheets.tsv'
    eval_df.to_csv(out_sheets, sep='\t', decimal=',', index=False)
    print(f"\nwrote {out}: {len(eval_df)} solutions from "
          f"{eval_df['puzzle'].nunique() if len(eval_df) else 0} puzzles")
    print(f"wrote {out_sheets} (for Google Sheets: tab separated, decimal comma)")

    if skipped:
        sk = pd.DataFrame(skipped)
        sk_path = os.path.splitext(out)[0] + '_skipped.csv'
        sk.to_csv(sk_path)
        print(f"skipped {len(sk)} (details in {sk_path}):")
        for reason, n in sk['reason'].value_counts().items():
            print(f"  {n:4d}  {reason}")

    if args.benchmark:
        write_stats(eval_df, out, args, len(puzzles), missing)

    if args.draw and len(eval_df):
        from draw_solution import draw_solution
        todo = eval_df if args.draw_all or 'improvable' not in eval_df else eval_df[eval_df['improvable']]
        print(f"\ndrawing {len(todo)} solution(s) into {args.draw}")
        gts = {}
        for r in todo.itertuples():
            try:
                if r.puzzle not in gts:
                    gts[r.puzzle] = load_ground_truth(os.path.join(preprocessing_folder, r.puzzle), theta_convention)
                png = os.path.join(args.draw, f"{r.puzzle}__{r.sol}.png")
                draw_solution(r.puzzle, os.path.join(experiments_folder, r.puzzle, r.exp, r.sol), png,
                              gt=gts[r.puzzle])
                print(f"  {png}")
            except Exception as e:  # a drawing problem must not lose the evaluation
                print(f"  {r.puzzle}/{r.sol}: drawing failed: {type(e).__name__}: {e}")
    else:
        if missing:
            print(f"WARNING: {len(missing)} puzzles without solutions: "
                  + ", ".join(m['puzzle'] for m in missing))
        flagged = improvable_lines(eval_df, args.gap)
        if flagged:
            print(f"margin for improvement, Q_pos_Best - Q_pos >= {args.gap} ({len(flagged)} solutions):")
            print("\n".join(flagged))


if __name__ == '__main__':
    main()
