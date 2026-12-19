#!/usr/bin/env python3
"""
shapley_explainer.py - exact Shapley values for "continuous tic-tac-toe".

THE GAME
  * 3x3 board; every square holds a value in [-1, 1] on a 0.25 grid.
  * A move adds or subtracts 0.25 to exactly one square (staying in [-1, 1]).
  * Eight lines (3 rows, 3 columns, 2 diagonals); a line's score is the sum of
    its three squares.
  * First line sum >= +2.0 -> Max wins.  First line sum <= -2.0 -> Min wins.

WHAT IS BEING EXPLAINED
  Shapley values need a scalar "model" f(board).  Here f is the *minimax value
  of the position* for a given side to move, searched `--depth` plies deep:
      - a position where a line has reached +2.0 / -2.0 is worth +/-(10 + bonus)
        (the bonus rewards winning sooner),
      - at the search horizon the position is scored by a static evaluation:
            sum over the 8 lines of clip(line_sum / 2.0, -1, 1) ** 3
        (lines close to the win threshold count far more than weak lines).
  Positive = good for Max, negative = good for Min.

THE PLAYERS / THE BACKGROUND
  The 9 squares are the 9 "players" of the cooperative game.  A coalition S of
  squares is "present": they keep their real values.  Squares NOT in S are
  replaced by the BACKGROUND VALUE (default 0.0, i.e. the empty board):
        v(S) = f(board with every square outside S set to the background)
  The Shapley value of square i is the exact weighted average of its marginal
  contribution v(S + {i}) - v(S) over all 2^8 coalitions S that exclude i:
        phi_i = sum_S  |S|! (9-|S|-1)! / 9!  *  [ v(S + {i}) - v(S) ]
  No sampling or approximation: all 2^9 = 512 coalitions are evaluated.
  Efficiency holds exactly:  sum_i phi_i = f(board) - f(background board).

USAGE
  python shapley_explainer.py                       # demo board -> shapley.png
  python shapley_explainer.py --board="0.75,0.75,0.25,-0.5,0.25,0,0,-0.75,0.5"
  python shapley_explainer.py --board="..." --to-move min --depth 4 --out x.png
  python shapley_explainer.py --random --seed 7
  python shapley_explainer.py --coalition-sizes=2,7   # restricted vs exact
  python shapley_explainer.py --self-test
(Use --board="..." with an equals sign so negative first values parse.)
"""
from __future__ import annotations

import argparse
import itertools
import math
import random
import re
import sys

N = 9                     # squares
Q = 0.25                  # one move, in real units
LIM = 4                   # |square| <= 1.0   (4 quarter-steps)
WIN = 8                   # |line sum| >= 2.0 (8 quarter-steps)
TERMINAL = 10.0           # base score of a won position
INF = float("inf")

LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),      # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),      # columns
    (0, 4, 8), (2, 4, 6),                 # diagonals
)
SQUARE_LINES = tuple(
    tuple(li for li, line in enumerate(LINES) if sq in line) for sq in range(N)
)

# Boards are tuples of 9 ints in units of 0.25 (exact arithmetic, no float drift).


# --------------------------------------------------------------------------- #
# Game logic / value function
# --------------------------------------------------------------------------- #
def line_sums(board):
    return [board[a] + board[b] + board[c] for a, b, c in LINES]


def terminal_value(sums, bonus):
    """+/-(TERMINAL+bonus) if a side has reached its threshold, else None."""
    hi = max(sums) >= WIN
    lo = min(sums) <= -WIN
    if hi and lo:
        return 0.0            # unreachable in real play; treated as contested
    if hi:
        return TERMINAL + bonus
    if lo:
        return -(TERMINAL + bonus)
    return None


def static_eval(sums):
    total = 0.0
    for s in sums:
        x = max(-1.0, min(1.0, s / WIN))
        total += x * x * x
    return total


class Solver:
    """Depth-limited minimax (alpha-beta) value of a position."""

    def __init__(self, depth):
        self.depth = depth
        self.cache = {}

    def evaluate(self, board, to_move):
        """to_move: +1 for Max, -1 for Min."""
        key = (board, to_move)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        b = list(board)
        sums = line_sums(b)
        val = terminal_value(sums, self.depth)
        if val is None:
            if self.depth == 0:
                val = static_eval(sums)
            else:
                val = self._search(b, sums, to_move, self.depth, -INF, INF)
        self.cache[key] = val
        return val

    def _search(self, b, sums, player, depth, alpha, beta):
        if depth == 0:
            return static_eval(sums)
        best = -INF if player > 0 else INF
        deltas = (1, -1) if player > 0 else (-1, 1)
        for sq in range(N):
            affected = SQUARE_LINES[sq]
            for d in deltas:
                nv = b[sq] + d
                if nv > LIM or nv < -LIM:
                    continue
                b[sq] = nv
                for li in affected:
                    sums[li] += d
                v = terminal_value(sums, depth - 1)
                if v is None:
                    v = self._search(b, sums, -player, depth - 1, alpha, beta)
                b[sq] -= d
                for li in affected:
                    sums[li] -= d
                if player > 0:
                    if v > best:
                        best = v
                    if best > alpha:
                        alpha = best
                else:
                    if v < best:
                        best = v
                    if best < beta:
                        beta = best
                if alpha >= beta:
                    return best
        return best


# --------------------------------------------------------------------------- #
# Exact Shapley values
# --------------------------------------------------------------------------- #
def masked_board(board, mask, bg):
    """Squares whose bit is set in `mask` keep their value; others -> background."""
    return tuple(board[i] if (mask >> i) & 1 else bg for i in range(N))


def coalition_table(board, to_move, depth, bg, progress=True):
    """v[mask] for all 2^9 coalitions.  Returns (v, unique_boards_evaluated)."""
    solver = Solver(depth)
    total = 1 << N
    v = [0.0] * total
    for mask in range(total):
        v[mask] = solver.evaluate(masked_board(board, mask, bg), to_move)
        if progress and (mask + 1) % 64 == 0:
            print(f"\r  coalitions evaluated: {mask + 1}/{total}",
                  end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)
    return v, len(solver.cache)


def shapley_from_table(v):
    """Exact Shapley values via the subset-weight formula."""
    fact = [math.factorial(k) for k in range(N + 1)]
    phi = [0.0] * N
    for i in range(N):
        bit = 1 << i
        for mask in range(1 << N):
            if mask & bit:
                continue
            s = bin(mask).count("1")
            w = fact[s] * fact[N - s - 1] / fact[N]
            phi[i] += w * (v[mask | bit] - v[mask])
    return phi


def shapley_restricted(v, sizes):
    """Shapley-style value using ONLY coalitions S (not containing i) whose size
    is in `sizes`.  For each allowed size, average the marginal contribution
    v(S + i) - v(S) over all coalitions of that size, then average the sizes
    with equal weight (the exact Shapley value is the same thing with sizes
    0..8: each size carries weight 1/9).  Needs only the coalitions of sizes
    s and s+1 for each allowed s, and need not satisfy efficiency."""
    sizes = sorted(set(sizes))
    phi = [0.0] * N
    for i in range(N):
        bit = 1 << i
        tot = {s: 0.0 for s in sizes}
        cnt = {s: 0 for s in sizes}
        for mask in range(1 << N):
            if mask & bit:
                continue
            s = bin(mask).count("1")
            if s in tot:
                tot[s] += v[mask | bit] - v[mask]
                cnt[s] += 1
        phi[i] = sum(tot[s] / cnt[s] for s in sizes) / len(sizes)
    return phi


def evals_needed(sizes):
    """Number of distinct coalitions whose value v(.) the restricted method needs."""
    need = set()
    for mask in range(1 << N):
        s = bin(mask).count("1")
        if s in sizes:
            need.add(mask)
            for i in range(N):
                if not (mask >> i) & 1:
                    need.add(mask | (1 << i))
    return len(need)


def shapley_by_permutations(v):
    """Definition-level check: average marginal contribution over all 9! orders."""
    phi = [0.0] * N
    count = 0
    for perm in itertools.permutations(range(N)):
        mask = 0
        for i in perm:
            bit = 1 << i
            phi[i] += v[mask | bit] - v[mask]
            mask |= bit
        count += 1
    return [p / count for p in phi]


# --------------------------------------------------------------------------- #
# Input parsing / printing
# --------------------------------------------------------------------------- #
def parse_board(text):
    parts = [p for p in re.split(r"[,/;\s]+", text.strip()) if p]
    if len(parts) != N:
        raise ValueError(f"--board needs 9 numbers (row by row), got {len(parts)}")
    out = []
    for p in parts:
        x = float(p)
        u = round(x / Q)
        if abs(u * Q - x) > 1e-9 or abs(u) > LIM:
            raise ValueError(f"board value {p} must be a multiple of 0.25 in [-1, 1]")
        out.append(u)
    return tuple(out)


def parse_background(x):
    u = round(x / Q)
    if abs(u * Q - x) > 1e-9 or abs(u) > LIM:
        raise ValueError("--background must be a multiple of 0.25 in [-1, 1]")
    return u


def random_board(rng):
    while True:
        b = tuple(rng.randint(-3, 3) for _ in range(N))
        if terminal_value(line_sums(b), 0) is None:
            return b


def grid_text(values, fmt):
    return "\n".join(
        "    " + "  ".join(f"{fmt(values[3 * r + c]):>8}" for c in range(3))
        for r in range(3)
    )


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def render(board, phi, meta, out, show=False, dpi=160, restricted=None, sizes=None):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize

    vals = np.array(board, float).reshape(3, 3) * Q
    ph = np.array(phi, float).reshape(3, 3)
    absph = np.abs(ph)
    tot = absph.sum()
    share = absph / tot * 100 if tot > 0 else np.zeros_like(absph)
    is_bg = (np.array(board).reshape(3, 3) == meta["bg_units"])

    def draw(ax, data, cmap_name, norm, texts, title, subs=None):
        cmap = plt.get_cmap(cmap_name)
        ax.imshow(data, cmap=cmap, norm=norm)
        ax.set_xticks(range(3), [1, 2, 3])
        ax.set_yticks(range(3), [1, 2, 3])
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=4)
        ax.tick_params(which="minor", length=0)
        for r in range(3):
            for c in range(3):
                rgba = cmap(norm(data[r, c]))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                col = "white" if lum < 0.5 else "black"
                ax.text(c, r, texts[r][c], ha="center", va="center",
                        fontsize=15, fontweight="bold", color=col)
                if subs and subs[r][c]:
                    ax.text(c, r + 0.33, subs[r][c], ha="center", va="center",
                            fontsize=8, color=col)
        ax.set_title(title, fontsize=12)

    n_panels = 4 if restricted is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(5.4 * n_panels, 6.2))
    side = "Max" if meta["to_move"] > 0 else "Min"

    draw(axes[0], vals, "RdBu", Normalize(-1, 1),
         [[f"{vals[r, c]:+.2f}" for c in range(3)] for r in range(3)],
         f"Board  ({side} to move)")

    m = max(float(absph.max()), 1e-9)
    subs_bg = [["= background" if is_bg[r, c] else "" for c in range(3)] for r in range(3)]
    if restricted is None:
        draw(axes[1], ph, "RdBu", Normalize(-m, m),
             [[f"{ph[r, c]:+.3f}" for c in range(3)] for r in range(3)],
             "Shapley value of each square\n(blue = pushes toward Max, red = toward Min)",
             subs_bg)
        draw(axes[2], share, "Greens", Normalize(0, max(float(share.max()), 1e-9)),
             [[f"{share[r, c]:.1f}%" for c in range(3)] for r in range(3)],
             "Importance of each square\n(|Shapley| as % of total |Shapley|)")
    else:
        rs = np.array(restricted, float).reshape(3, 3)
        m = max(m, float(np.abs(rs).max()), 1e-9)
        diff = rs - ph
        md = max(float(np.abs(diff).max()), 1e-9)
        size_txt = ",".join(str(s) for s in sizes)
        draw(axes[1], ph, "RdBu", Normalize(-m, m),
             [[f"{ph[r, c]:+.3f}" for c in range(3)] for r in range(3)],
             "EXACT Shapley value\n(all 512 coalitions)", subs_bg)
        draw(axes[2], rs, "RdBu", Normalize(-m, m),
             [[f"{rs[r, c]:+.3f}" for c in range(3)] for r in range(3)],
             f"RESTRICTED value\n(only coalitions of size {size_txt})", subs_bg)
        draw(axes[3], diff, "PRGn", Normalize(-md, md),
             [[f"{diff[r, c]:+.3f}" for c in range(3)] for r in range(3)],
             "Restricted minus exact\n(0 everywhere = theory holds)")

    fig.suptitle("Shapley explanation - continuous tic-tac-toe", fontsize=15, y=0.99)
    fig.text(
        0.5, 0.02,
        f"value function: depth-{meta['depth']} minimax, {side} to move   |   "
        f"background for absent squares = {meta['bg_units'] * Q:+.2f}   |   "
        f"f(board) = {meta['f_full']:+.3f},  f(background board) = {meta['f_base']:+.3f},  "
        f"sum of exact Shapley = {sum(phi):+.3f}",
        ha="center", fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(out, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def self_test():
    failures = 0

    def check(name, cond, detail=""):
        nonlocal failures
        print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")
        if not cond:
            failures += 1

    print("Running self-tests (depth 2)...")
    board = parse_board("0.5,0.25,-0.25, 0.25,0.75,0, -0.25,0,-0.5")  # transpose-symmetric
    v, _ = coalition_table(board, +1, 2, 0, progress=False)
    phi = shapley_from_table(v)

    check("efficiency: sum(phi) == f(board) - f(background)",
          abs(sum(phi) - (v[-1] - v[0])) < 1e-9,
          f"({sum(phi):.6f} vs {v[-1] - v[0]:.6f})")

    perm = shapley_by_permutations(v)
    err = max(abs(a - b) for a, b in zip(phi, perm))
    check("subset formula == average over all 9! orderings", err < 1e-9, f"(max diff {err:.2e})")

    allsz = shapley_restricted(v, range(N))
    check("restricted estimator with ALL sizes 0..8 reproduces exact Shapley",
          max(abs(a - b) for a, b in zip(allsz, phi)) < 1e-9)

    check("symmetry: transpose-symmetric board gives phi[r][c] == phi[c][r]",
          all(abs(phi[3 * r + c] - phi[3 * c + r]) < 1e-9 for r in range(3) for c in range(3)))

    # one-move win threatened in the top row, everything else empty (= background)
    b2 = parse_board("0.75,0.75,0.25, 0,0,0, 0,0,0")
    v2, _ = coalition_table(b2, +1, 1, 0, progress=False)
    p2 = shapley_from_table(v2)
    check("dummy: squares equal to the background get exactly 0",
          all(p2[i] == 0.0 for i in range(3, 9)))
    check("win threat: top-row squares carry all the credit",
          all(p2[i] > 3.0 for i in range(3)) and abs(sum(p2) - (v2[-1] - v2[0])) < 1e-9,
          f"({[round(x, 3) for x in p2[:3]]})")

    print("All self-tests passed." if failures == 0 else f"{failures} self-test(s) FAILED.")
    return 1 if failures else 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
DEMO_BOARD = "0.75,0.5,0.25, -0.5,0.25,0, 0,-0.75,0.5"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Exact Shapley values of each square in continuous tic-tac-toe.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Absent squares are replaced by --background (default 0.0 = empty board).",
    )
    ap.add_argument("--board", help='9 values row by row, e.g. --board="0.5,0,-0.25,0,1,0,0,0,0.25"')
    ap.add_argument("--random", action="store_true", help="use a random non-terminal board")
    ap.add_argument("--seed", type=int, default=None, help="seed for --random")
    ap.add_argument("--to-move", choices=["max", "min"], default="max", help="side to move (default max)")
    ap.add_argument("--depth", type=int, default=3, help="minimax search depth in plies (default 3; 0 = static eval only)")
    ap.add_argument("--background", type=float, default=0.0, help="value for absent squares (multiple of 0.25; default 0.0)")
    ap.add_argument("--coalition-sizes", default=None, metavar="LIST",
                    help="also compute a RESTRICTED Shapley value using only coalitions S "
                         "(squares already present, excluding the one being valued) of these "
                         "sizes, e.g. --coalition-sizes=2,7, and compare it with the exact "
                         "value. Sizes must be in 0..8.")
    ap.add_argument("--out", default="shapley.png", help="output image path (default shapley.png)")
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--show", action="store_true", help="also open the figure in a window")
    ap.add_argument("--no-plot", action="store_true", help="skip image output")
    ap.add_argument("--self-test", action="store_true", help="run correctness checks and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.depth < 0:
        ap.error("--depth must be >= 0")

    sizes = None
    if args.coalition_sizes:
        try:
            sizes = sorted({int(x) for x in re.split(r"[,\s]+", args.coalition_sizes.strip()) if x})
        except ValueError:
            ap.error("--coalition-sizes must be a comma-separated list of integers")
        if not sizes or min(sizes) < 0 or max(sizes) > N - 1:
            ap.error("--coalition-sizes values must be in 0..8")

    try:
        if args.random:
            board = random_board(random.Random(args.seed))
        else:
            board = parse_board(args.board if args.board else DEMO_BOARD)
        bg = parse_background(args.background)
    except ValueError as e:
        ap.error(str(e))

    to_move = 1 if args.to_move == "max" else -1
    if terminal_value(line_sums(board), 0) is not None:
        print("Note: this board already contains a winning line; values reflect a finished game.",
              file=sys.stderr)

    print(f"Evaluating all {1 << N} coalitions (depth-{args.depth} minimax, "
          f"{args.to_move.capitalize()} to move)...", file=sys.stderr)
    v, uniq = coalition_table(board, to_move, args.depth, bg)
    phi = shapley_from_table(v)
    f_full, f_base = v[-1], v[0]
    assert abs(sum(phi) - (f_full - f_base)) < 1e-9, "efficiency violated"

    fmt_val = lambda u: f"{u * Q:+.2f}"
    print()
    print(f"Background value (used for squares absent from a coalition): {bg * Q:+.2f}")
    print(f"  -> background board f = {f_base:+.4f}   (all 9 squares = {bg * Q:+.2f})")
    print(f"  -> actual board     f = {f_full:+.4f}")
    print(f"  -> f(board) - f(background) = {f_full - f_base:+.4f} = sum of Shapley values")
    print(f"  ({uniq} distinct boards evaluated for {1 << N} coalitions)\n")
    print("Board:")
    print(grid_text(board, fmt_val))
    print("\nShapley values (positive favours Max, negative favours Min):")
    print(grid_text(phi, lambda x: f"{x:+.4f}"))
    tot = sum(abs(x) for x in phi)
    print("\nRanking by importance (|Shapley|):")
    for rank, i in enumerate(sorted(range(N), key=lambda k: -abs(phi[k])), 1):
        pct = abs(phi[i]) / tot * 100 if tot else 0.0
        print(f"  {rank}. row {i // 3 + 1}, col {i % 3 + 1}: "
              f"{phi[i]:+.4f}  ({pct:4.1f}%)")

    restricted = None
    if sizes:
        restricted = shapley_restricted(v, sizes)
        diffs = [r - e for r, e in zip(restricted, phi)]
        size_txt = ",".join(str(s) for s in sizes)
        print(f"\nRESTRICTED values (only coalitions of size {size_txt}; "
              f"{evals_needed(set(sizes))} of {1 << N} coalition values needed):")
        print(grid_text(restricted, lambda x: f"{x:+.4f}"))
        print("\nRestricted minus exact:")
        print(grid_text(diffs, lambda x: f"{x:+.4f}"))
        rank_e = sorted(range(N), key=lambda k: -abs(phi[k]))
        rank_r = sorted(range(N), key=lambda k: -abs(restricted[k]))
        print(f"\n  max |restricted - exact| = {max(abs(d) for d in diffs):.4f}"
              f"   (largest exact |phi| = {max(abs(x) for x in phi):.4f})")
        print(f"  sum(restricted) = {sum(restricted):+.4f}  vs  f(board)-f(background) = {f_full - f_base:+.4f}")
        print(f"  importance ranking identical: {'yes' if rank_e == rank_r else 'no'}")
        print(f"  all values identical (to 1e-9): "
              f"{'YES' if max(abs(d) for d in diffs) < 1e-9 else 'NO'}")

    if not args.no_plot:
        meta = dict(depth=args.depth, to_move=to_move, bg_units=bg, f_full=f_full, f_base=f_base)
        render(board, phi, meta, args.out, show=args.show, dpi=args.dpi,
               restricted=restricted, sizes=sizes)
        print(f"\nSaved image: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
