from __future__ import annotations

import argparse

from engine import ChessBoard, STARTING_FEN


def perft(board: ChessBoard, depth: int) -> int:
    if depth == 0:
        return 1
    total = 0
    for move in board.legal_moves():
        board.make_move(move)
        total += perft(board, depth - 1)
        board.unmake_move()
    return total


def divide(board: ChessBoard, depth: int) -> list[tuple[str, int]]:
    rows = []
    for move in board.legal_moves():
        board.make_move(move)
        nodes = perft(board, depth - 1)
        board.unmake_move()
        rows.append((move.to_uci(), nodes))
    return sorted(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Perft move-generation checker.")
    parser.add_argument("--fen", default=STARTING_FEN)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--divide", action="store_true")
    args = parser.parse_args()

    board = ChessBoard(args.fen)
    if args.divide:
        for move, nodes in divide(board, args.depth):
            print(f"{move}: {nodes}")
    print(perft(board, args.depth))


if __name__ == "__main__":
    main()
