from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from book import DEFAULT_BOOK_PATH, build_opening_book


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = PROJECT_ROOT / "models" / "value_model.keras"
DEFAULT_PGN_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst"
DEFAULT_PGN_PATH = DATA_DIR / "lichess_db_standard_rated_2013-01.pgn.zst"


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Using existing data file: {output_path}")
        return

    print(f"Downloading {url}")
    print(f"Saving to {output_path}")
    with urllib.request.urlopen(url) as response, output_path.open("wb") as fh:
        total = int(response.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(f"\r{downloaded / 1024 / 1024:.1f} MB / {total / 1024 / 1024:.1f} MB ({pct:.1f}%)", end="")
    print("\nDownload complete.")


def ensure_zstandard() -> None:
    try:
        import zstandard  # noqa: F401
    except ImportError:
        raise SystemExit(
            "Missing dependency: zstandard. Run this once:\n"
            "python -m pip install -r requirements.txt"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command setup for a stronger local chess AI.")
    parser.add_argument("--url", default=DEFAULT_PGN_URL)
    parser.add_argument("--pgn", type=Path, default=DEFAULT_PGN_PATH)
    parser.add_argument("--book-games", type=int, default=5_000)
    parser.add_argument("--train-games", type=int, default=1_000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--min-elo", type=int, default=1400)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-book", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    ensure_zstandard()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "models").mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        download_file(args.url, args.pgn)

    if not args.skip_book:
        build_opening_book(
            args.pgn,
            output_path=DEFAULT_BOOK_PATH,
            max_games=args.book_games,
            max_plies=20,
            min_elo=args.min_elo,
            min_count=2,
        )

    if not args.skip_train and args.train_games > 0:
        from model import load_or_create_model, save_model, train_value_model
        from train import positions_from_pgn

        positions, labels = positions_from_pgn(args.pgn, max_games=args.train_games)
        if len(positions):
            model = load_or_create_model(MODEL_PATH)
            train_value_model(model, positions, labels, epochs=args.epochs, batch_size=args.batch_size)
            save_model(model, MODEL_PATH)
            print(f"Saved trained model to {MODEL_PATH}")
        else:
            print("No training positions parsed; skipped model training.")

    print("\nSetup complete.")
    print('Play with: python main.py --depth 4 --time-limit 5')
    print('For faster moves: python main.py --depth 3 --time-limit 2')


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
        sys.exit(130)
