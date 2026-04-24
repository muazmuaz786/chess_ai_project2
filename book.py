from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Iterable, Optional

from engine import WHITE, ChessBoard, Move, legal_move_from_san


DEFAULT_BOOK_PATH = Path(__file__).resolve().parent / "data" / "opening_book.json"
RESULT_VALUES = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


@dataclass
class BookEntry:
    move: str
    count: int
    score: float

    @property
    def average_score(self) -> float:
        return self.score / self.count if self.count else 0.0


class OpeningBook:
    def __init__(self, entries: dict[str, list[BookEntry]]):
        self.entries = entries

    @classmethod
    def load(cls, path: str | Path = DEFAULT_BOOK_PATH) -> "OpeningBook":
        book_path = Path(path)
        if not book_path.exists():
            return cls({})
        raw = json.loads(book_path.read_text(encoding="utf-8"))
        entries = {
            key: [BookEntry(move=item["move"], count=item["count"], score=item["score"]) for item in value]
            for key, value in raw.items()
        }
        return cls(entries)

    def choose_move(
        self,
        board: ChessBoard,
        min_count: int = 2,
        randomize: bool = True,
        seed: int | None = None,
    ) -> Optional[Move]:
        choices = [entry for entry in self.entries.get(board.position_key(), []) if entry.count >= min_count]
        if not choices:
            return None

        legal_by_uci = {move.to_uci(): move for move in board.legal_moves()}
        choices = [entry for entry in choices if entry.move in legal_by_uci]
        if not choices:
            return None

        choices.sort(key=lambda entry: (entry.count, entry.average_score), reverse=True)
        if not randomize or len(choices) == 1:
            return legal_by_uci[choices[0].move]

        rng = Random(seed)
        top = choices[: min(5, len(choices))]
        weights = [max(1.0, entry.count * (1.0 + 0.25 * entry.average_score)) for entry in top]
        selected = rng.choices(top, weights=weights, k=1)[0]
        return legal_by_uci[selected.move]


def build_opening_book(
    pgn_path: str | Path,
    output_path: str | Path = DEFAULT_BOOK_PATH,
    max_games: int = 50_000,
    max_plies: int = 20,
    min_elo: int = 1400,
    min_count: int = 2,
) -> dict[str, list[BookEntry]]:
    counts: dict[str, dict[str, list[float]]] = {}
    parsed = 0
    skipped = 0

    for tags, moves_text in iter_pgn_records(Path(pgn_path)):
        if max_games and parsed >= max_games:
            break
        result = tags.get("Result")
        if result not in RESULT_VALUES:
            skipped += 1
            continue
        if tags.get("Variant", "Standard") not in {"Standard", "From Position"}:
            skipped += 1
            continue
        if tags.get("WhiteTitle") == "BOT" or tags.get("BlackTitle") == "BOT":
            skipped += 1
            continue
        white_elo = parse_elo(tags.get("WhiteElo", "0"))
        black_elo = parse_elo(tags.get("BlackElo", "0"))
        if white_elo < min_elo or black_elo < min_elo:
            skipped += 1
            continue

        board = ChessBoard()
        tokens = strip_pgn_noise(moves_text).split()
        try:
            for ply, san in enumerate(tokens[:max_plies]):
                if san in RESULT_VALUES or san == "*":
                    break
                key = board.position_key()
                move = legal_move_from_san(board, san)
                side_result = RESULT_VALUES[result] if board.turn == WHITE else -RESULT_VALUES[result]
                counts.setdefault(key, {}).setdefault(move.to_uci(), [0.0, 0.0])
                counts[key][move.to_uci()][0] += 1.0
                counts[key][move.to_uci()][1] += side_result
                board.make_move(move)
        except ValueError:
            skipped += 1
            continue

        parsed += 1
        if parsed % 1000 == 0:
            print(f"book games parsed: {parsed}; skipped: {skipped}; positions: {len(counts)}")

    entries: dict[str, list[BookEntry]] = {}
    for key, move_stats in counts.items():
        move_entries = [
            BookEntry(move=move, count=int(values[0]), score=float(values[1]))
            for move, values in move_stats.items()
            if values[0] >= min_count
        ]
        if move_entries:
            move_entries.sort(key=lambda entry: (entry.count, entry.average_score), reverse=True)
            entries[key] = move_entries[:12]

    serializable = {
        key: [{"move": entry.move, "count": entry.count, "score": entry.score} for entry in value]
        for key, value in entries.items()
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(f"saved opening book: {output} ({len(entries)} positions, {parsed} games, {skipped} skipped)")
    return entries


def iter_pgn_records(path: Path) -> Iterable[tuple[dict[str, str], str]]:
    text = read_text_maybe_zst(path)
    tags: dict[str, str] = {}
    moves: list[str] = []
    in_moves = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("["):
            if in_moves and tags:
                yield tags, " ".join(moves)
                tags = {}
                moves = []
                in_moves = False
            match = re.match(r'\[([A-Za-z0-9_]+)\s+"(.*)"\]', line)
            if match:
                tags[match.group(1)] = match.group(2)
        else:
            in_moves = True
            moves.append(line)

    if tags and moves:
        yield tags, " ".join(moves)


def read_text_maybe_zst(path: Path) -> str:
    if path.suffix.lower() != ".zst":
        return path.read_text(encoding="utf-8", errors="replace")
    try:
        import zstandard as zstd
    except ImportError as exc:
        raise SystemExit("Install zstandard first: pip install zstandard") from exc
    with zstd.open(path, mode="rt", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def parse_elo(value: str | None) -> int:
    if not value or not value.isdigit():
        return 0
    return int(value)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an opening book from PGN games.")
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_BOOK_PATH)
    parser.add_argument("--max-games", type=int, default=50_000)
    parser.add_argument("--max-plies", type=int, default=20)
    parser.add_argument("--min-elo", type=int, default=1400)
    parser.add_argument("--min-count", type=int, default=2)
    args = parser.parse_args()
    build_opening_book(
        args.pgn,
        output_path=args.out,
        max_games=args.max_games,
        max_plies=args.max_plies,
        min_elo=args.min_elo,
        min_count=args.min_count,
    )


if __name__ == "__main__":
    main()
