# Shapley explainer for continuous tic-tac-toe

Command-line tool that computes the **exact Shapley value of each of the 9 squares** for a
position in the continuous tic-tac-toe variant, and saves an image showing the board, the
signed Shapley values, and each square's share of total importance.

## Rules assumed

- 3x3 board, each square in [-1, 1] on a 0.25 grid.
- A move adds or subtracts 0.25 on one square (clamped to [-1, 1]). Either player may do either.
- Eight line sums (3 rows, 3 columns, 2 diagonals).
- A line sum >= +2.0 means Max wins immediately; <= -2.0 means Min wins immediately.
  (A line reaching -2.0 gives Min the win regardless of who made the move.)

## Install and run

```bash
pip install -r requirements.txt

python shapley_explainer.py                                   # demo board -> shapley.png
python shapley_explainer.py --board="0.75,0.75,0.25,-0.5,0.25,0,0,-0.75,0.5"
python shapley_explainer.py --board="..." --to-move min --depth 4 --out min_view.png
python shapley_explainer.py --random --seed 7
python shapley_explainer.py --self-test                       # correctness checks
```

Use `--board="..."` with an equals sign so a leading negative number parses. The board is 9
values read row by row (top row first).

Options: `--to-move {max,min}`, `--depth N` (default 3), `--background X` (default 0.0),
`--out FILE`, `--dpi N`, `--show`, `--no-plot`.

## What the Shapley value means here

**Players.** The 9 squares.

**Model being explained, f(board).** The depth-limited minimax value of the position for
the side to move:

- a position where a line has reached the win threshold scores +/-(10 + bonus), where the
  bonus rewards winning sooner;
- at the search horizon, a static evaluation: the sum over the 8 lines of
  `clip(line_sum / 2.0, -1, 1) ** 3`, so lines near the threshold matter far more than weak
  ones.

Positive values favour Max, negative favour Min. Because a full solution of the game is not
tractable (moves can be undone, so the game graph has cycles), the search depth is part of
the model. Changing `--depth` or `--to-move` changes what is being explained.

**Background value: 0.0.** A coalition S of squares is "present" and keeps its real values;
every square outside S is set to the background value:

    v(S) = f(board with all squares outside S set to 0.0)

0.0 is the empty starting board and the neutral point between Max and Min. Set it with
`--background` (any multiple of 0.25 in [-1, 1]).

**Exact computation.** All 2^9 = 512 coalitions are evaluated, and

    phi_i = sum over S not containing i of  |S|! (8-|S|)! / 9!  *  [ v(S + i) - v(S) ]

No sampling. Guarantees (checked by `--self-test`):

- Efficiency: sum of phi_i = f(board) - f(background board).
- The subset formula equals the average marginal contribution over all 9! orderings.
- A square whose value equals the background is a dummy and gets exactly 0.
- Symmetric positions give symmetric values.

## Reading the image

1. Board: current values, with the side to move.
2. Shapley value per square: blue pushes the evaluation toward Max, red toward Min.
3. Importance: |phi| as a percentage of the sum of all |phi|.

The footer lists the value function, the background, f(board), f(background board), and
the sum of the Shapley values.

## Notes and limits

- Values are explained relative to the chosen background, so a different background gives
  different attributions.
- A depth-limited minimax is a model of the position, not a full game solution.
- Boards that already contain a winning line are accepted (a warning is printed).
- Runtime is under a second for depths up to 4 on typical boards.
