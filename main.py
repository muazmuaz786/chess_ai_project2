from __future__ import annotations

import argparse
from pathlib import Path

from engine import BLACK, WHITE
from gui import ChessGUI


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Play the scratch Python/TensorFlow chess AI.")
    parser.add_argument("--human", choices=["white", "black", "both"], default="white")
    parser.add_argument("--depth", type=int, default=4, help="Alpha-beta search depth for the AI.")
    parser.add_argument("--quiescence-depth", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=5.0, help="Per-move AI time limit in seconds.")
    parser.add_argument("--eval-mode", choices=["classical", "hybrid", "neural"], default="classical")
    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "models" / "value_model.keras",
        help="TensorFlow .keras model path. If missing, an untrained model is created.",
    )
    parser.add_argument(
        "--material-only",
        action="store_true",
        help="Legacy alias for --eval-mode classical.",
    )
    parser.add_argument("--book", type=Path, default=project_root / "data" / "opening_book.json")
    parser.add_argument("--no-book", action="store_true", help="Disable opening book moves.")
    args = parser.parse_args()

    if args.human == "both":
        ai = None
        human_color = None
    else:
        from ai import NeuralAlphaBetaAI

        human_color = WHITE if args.human == "white" else BLACK
        ai = NeuralAlphaBetaAI(
            model_path=args.model,
            depth=args.depth,
            quiescence_depth=args.quiescence_depth,
            time_limit=args.time_limit,
            eval_mode="classical" if args.material_only else args.eval_mode,
            book_path=args.book,
            use_book=not args.no_book,
        )

    ChessGUI(ai=ai, human_color=human_color).run()


if __name__ == "__main__":
    main()
