from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np

from ai import NeuralAlphaBetaAI
from book import read_text_maybe_zst
from engine import WHITE, ChessBoard, legal_move_from_san
from model import (
    INPUT_SHAPE,
    encode_board,
    load_or_create_model,
    material_value,
    save_model,
    train_value_model,
)


RESULT_VALUES = {
    "1-0": 1.0,
    "0-1": -1.0,
    "1/2-1/2": 0.0,
}


def strip_pgn_noise(text: str) -> str:
    text = text.replace("\ufeff", "")
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\{[^}]*\}", " ", text, flags=re.DOTALL)
    text = re.sub(r";[^\n\r]*", " ", text)
    text = re.sub(r"\$\d+", " ", text)
    text = _remove_variations(text)
    text = re.sub(r"\d+\.(?:\.\.)?", " ", text)
    return text


def _remove_variations(text: str) -> str:
    output = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            output.append(char)
    return "".join(output)


def pgn_games(text: str) -> Iterable[Tuple[List[str], str]]:
    tokens = strip_pgn_noise(text).split()
    moves: List[str] = []
    for token in tokens:
        if token in RESULT_VALUES or token == "*":
            yield moves, token
            moves = []
        else:
            moves.append(token)
    if moves:
        yield moves, "*"


def positions_from_pgn(
    path: str | Path,
    max_games: int = 0,
    strict: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    text = read_text_maybe_zst(Path(path))
    positions: list[np.ndarray] = []
    labels: list[float] = []
    parsed_games = 0
    skipped_games = 0

    for san_moves, result in pgn_games(text):
        if max_games and parsed_games >= max_games:
            break
        if result not in RESULT_VALUES:
            skipped_games += 1
            continue

        board = ChessBoard()
        game_positions: list[np.ndarray] = []
        try:
            for san in san_moves:
                move = legal_move_from_san(board, san)
                game_positions.append(encode_board(board))
                board.make_move(move)
        except ValueError:
            skipped_games += 1
            if strict:
                raise
            continue

        parsed_games += 1
        positions.extend(game_positions)
        labels.extend([RESULT_VALUES[result]] * len(game_positions))

    print(f"PGN parsed games: {parsed_games}; skipped games: {skipped_games}; positions: {len(positions)}")
    return _arrays_from_samples(positions, labels)


def self_play_positions(
    games: int,
    max_plies: int,
    strategy: str = "random",
    model_path: str | Path = "models/value_model.keras",
    depth: int = 1,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    positions: list[np.ndarray] = []
    labels: list[float] = []
    ai = NeuralAlphaBetaAI(model_path=model_path, depth=depth) if strategy == "ai" else None

    for game_index in range(games):
        board = ChessBoard()
        game_positions: list[np.ndarray] = []
        for _ in range(max_plies):
            status = board.game_status()
            if status.is_over:
                break
            legal = board.legal_moves()
            if not legal:
                break
            game_positions.append(encode_board(board))
            if ai is None:
                move = legal[int(rng.integers(len(legal)))]
            else:
                result = ai.choose_move(board)
                move = result.move or legal[int(rng.integers(len(legal)))]
            board.make_move(move)

        label = result_value_from_board(board)
        positions.extend(game_positions)
        labels.extend([label] * len(game_positions))
        print(f"self-play game {game_index + 1}/{games}: {len(game_positions)} positions, label {label:.3f}")

    return _arrays_from_samples(positions, labels)


def result_value_from_board(board: ChessBoard) -> float:
    status = board.game_status()
    if status.state == "checkmate":
        return 1.0 if status.winner == WHITE else -1.0
    if status.is_over:
        return 0.0
    return material_value(board)


def _arrays_from_samples(positions: list[np.ndarray], labels: list[float]) -> Tuple[np.ndarray, np.ndarray]:
    if not positions:
        return np.zeros((0, *INPUT_SHAPE), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.stack(positions).astype(np.float32), np.asarray(labels, dtype=np.float32)


def save_dataset(path: str | Path, positions: np.ndarray, labels: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, positions=positions, labels=labels)


def load_dataset(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["positions"].astype(np.float32), data["labels"].astype(np.float32)


def combine_datasets(datasets: list[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    non_empty = [(x, y) for x, y in datasets if len(x)]
    if not non_empty:
        return _arrays_from_samples([], [])
    positions = np.concatenate([x for x, _ in non_empty], axis=0)
    labels = np.concatenate([y for _, y in non_empty], axis=0)
    return positions, labels


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train the scratch TensorFlow chess value network.")
    parser.add_argument("--pgn", type=Path, help="Raw PGN file to parse manually.")
    parser.add_argument("--max-games", type=int, default=0, help="Limit PGN games; 0 means all.")
    parser.add_argument("--strict", action="store_true", help="Fail on the first PGN move that cannot be parsed.")
    parser.add_argument("--self-play", type=int, default=0, help="Number of self-play games to generate.")
    parser.add_argument("--self-play-strategy", choices=["random", "ai"], default="random")
    parser.add_argument("--self-play-depth", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=180)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dataset-in", type=Path, help="Load an existing .npz dataset.")
    parser.add_argument("--dataset-out", type=Path, help="Save generated data to .npz.")
    parser.add_argument("--model", type=Path, default=project_root / "models" / "value_model.keras")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    datasets: list[Tuple[np.ndarray, np.ndarray]] = []
    if args.dataset_in:
        datasets.append(load_dataset(args.dataset_in))
    if args.pgn:
        datasets.append(positions_from_pgn(args.pgn, max_games=args.max_games, strict=args.strict))
    if args.self_play:
        datasets.append(
            self_play_positions(
                games=args.self_play,
                max_plies=args.max_plies,
                strategy=args.self_play_strategy,
                model_path=args.model,
                depth=args.self_play_depth,
                seed=args.seed,
            )
        )

    positions, labels = combine_datasets(datasets)
    if not len(positions):
        raise SystemExit("No training positions were generated or loaded.")

    print(f"Training positions: {positions.shape}; labels: {labels.shape}")
    if args.dataset_out:
        save_dataset(args.dataset_out, positions, labels)
        print(f"Saved dataset to {args.dataset_out}")

    model = load_or_create_model(args.model)
    train_value_model(model, positions, labels, epochs=args.epochs, batch_size=args.batch_size)
    save_model(model, args.model)
    print(f"Saved model to {args.model}")


if __name__ == "__main__":
    main()
