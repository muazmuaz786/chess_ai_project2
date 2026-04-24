# Scratch TensorFlow Chess AI

This project is a ground-up chess application in Python. It does not use `python-chess`, Stockfish, chess APIs, pretrained models, or any external chess logic. The board, rules, legal move generation, SAN parsing, GUI, TensorFlow value network, and search are implemented locally.

## Project Layout

```text
chess_ai_project/
  main.py              # playable pygame application
  gui.py               # board UI, move input, promotion picker, status panel
  engine.py            # board state, legal moves, rules, SAN/UCI helpers
  ai.py                # alpha-beta search using the TensorFlow value model
  model.py             # board encoding and Keras value network
  train.py             # manual PGN parser, self-play data, training CLI
  book.py              # opening book builder from PGN games
  evaluation.py        # handcrafted chess evaluation for stronger play
  setup_1500.py        # one-command data/book/model setup
  perft.py             # move-generation correctness checker
  data/                # place PGN files or generated datasets here
  models/              # saved TensorFlow .keras models
  tests/               # unit tests for core chess rules
  requirements.txt
```

## Install

Use Python 3.9+.

```bash
cd chess_ai_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Easiest Path

For a stronger local bot without understanding the internals, run:

```bash
python -m pip install -r requirements.txt
python setup_1500.py
python main.py --depth 4 --time-limit 5
```

That downloads a small public Lichess PGN archive, builds `data/opening_book.json`, trains `models/value_model.keras`, and leaves the app ready to play.

For a faster setup that skips neural training and still gets the stronger classical engine:

```bash
python setup_1500.py --skip-train
python main.py --depth 4 --time-limit 5
```

## Play

```bash
python main.py
```

Useful options:

```bash
python main.py --human black --depth 4
python main.py --human both
python main.py --depth 4 --time-limit 5
python main.py --depth 3 --time-limit 2
```

The default AI uses the stronger classical evaluator. TensorFlow is optional:

```bash
python main.py --eval-mode hybrid --depth 4 --time-limit 5
```

Use `hybrid` only after `models/value_model.keras` has been trained.

## Engine Design

`engine.py` represents the board as an 8x8 array of piece characters:

- Uppercase pieces are White: `PNBRQK`
- Lowercase pieces are Black: `pnbrqk`
- Empty squares are `.`

The engine implements:

- Pseudo-legal move generation for every piece
- Legal move filtering by making/unmaking moves and checking king safety
- Check, checkmate, stalemate
- Castling, including attacked-square restrictions
- En passant
- Promotion to queen, rook, bishop, or knight
- Fifty-move draw, threefold repetition tracking, and basic insufficient material
- Manual SAN and UCI move conversion

## Neural Network

`model.py` encodes a board as an `8 x 8 x 18` tensor:

- 12 piece planes
- Side-to-move plane
- 4 castling-right planes
- En-passant target plane

The model is a small residual convolutional value network. It outputs one scalar in `[-1, 1]` from White's perspective:

- `1.0`: winning for White
- `0.0`: draw/equal
- `-1.0`: winning for Black

`ai.py` uses iterative deepening, alpha-beta search, a transposition table, killer/history move ordering, check extensions, quiescence search, and an optional opening book. Leaf positions use the handcrafted evaluator by default; a trained TensorFlow model can be blended in with `--eval-mode hybrid`.

## Training

Train from raw PGN:

```bash
python train.py --pgn data/games.pgn --epochs 5 --batch-size 128
```

Build an opening book from PGN:

```bash
python book.py --pgn data/games.pgn --max-games 30000 --min-elo 1400
```

Generate self-play data:

```bash
python train.py --self-play 100 --max-plies 180 --epochs 3
```

Save generated data for later:

```bash
python train.py --pgn data/games.pgn --dataset-out data/value_data.npz --epochs 1
python train.py --dataset-in data/value_data.npz --epochs 10
```

The PGN parser is manual. It strips headers, comments, variations, NAGs, and move numbers, then resolves SAN moves by comparing them against legal moves from the local engine.

## Strength Reality

This is a serious implementation, but it is not a 2500-strength chess system out of the box. A realistic attempt at that level needs:

- Millions to billions of high-quality positions or large-scale self-play games
- A much larger policy/value architecture or separate policy head
- Stronger search, likely MCTS with batched neural inference
- GPU/TPU training and careful hyperparameter tuning
- Opening, endgame, and time-management work
- Continuous evaluation against fixed test suites and external engines

External engines may be useful only as evaluation opponents or test baselines. They are not used by this project for move generation, play, training labels, or in-game decisions.

## Evaluation Ideas

Use these progressively:

- Unit tests and perft-style node counts for legal move generation
- Tactical suites such as mate-in-one or mate-in-two positions
- Self-play Elo tracking between saved model versions
- Match play against known engines strictly for offline evaluation

Do not claim rating strength without measured match results under fixed time controls.
