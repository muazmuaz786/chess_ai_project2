from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from book import DEFAULT_BOOK_PATH, OpeningBook
from engine import BLACK, WHITE, ChessBoard, Move, PIECE_VALUES
from evaluation import CHECKMATE_SCORE, evaluate_board, relative_evaluation


EXACT = "exact"
LOWER = "lower"
UPPER = "upper"


class SearchTimeout(Exception):
    pass


@dataclass
class SearchResult:
    move: Optional[Move]
    value: float
    depth: int
    nodes: int
    from_book: bool = False


@dataclass
class TTEntry:
    depth: int
    value: int
    flag: str
    best_move: Optional[Move]


class NeuralAlphaBetaAI:
    """
    Practical chess AI core.

    Default mode is classical evaluation because an untrained neural network is
    weak. TensorFlow can still be used with eval_mode='hybrid' or 'neural' after
    training a model with train.py.
    """

    def __init__(
        self,
        model_path: str | Path = "models/value_model.keras",
        depth: int = 4,
        quiescence_depth: int = 4,
        time_limit: Optional[float] = 5.0,
        use_model: bool = False,
        eval_mode: str = "classical",
        book_path: str | Path | None = DEFAULT_BOOK_PATH,
        use_book: bool = True,
    ):
        if use_model and eval_mode == "classical":
            eval_mode = "hybrid"
        if eval_mode not in {"classical", "hybrid", "neural"}:
            raise ValueError("eval_mode must be classical, hybrid, or neural")

        self.depth = depth
        self.quiescence_depth = quiescence_depth
        self.time_limit = time_limit
        self.eval_mode = eval_mode
        self.model = None
        if eval_mode in {"hybrid", "neural"}:
            from model import load_or_create_model

            self.model = load_or_create_model(model_path)

        self.book = OpeningBook.load(book_path) if use_book and book_path else OpeningBook({})
        self.nodes = 0
        self.deadline: Optional[float] = None
        self.tt: dict[str, TTEntry] = {}
        self.killers: dict[int, list[Move]] = {}
        self.history: dict[tuple[int, int, int, int, Optional[str]], int] = {}

    def choose_move(self, board: ChessBoard) -> SearchResult:
        legal = board.legal_moves()
        if not legal:
            return SearchResult(None, self._terminal_or_eval(board, 0), 0, 0)

        book_move = self.book.choose_move(board)
        if book_move is not None:
            return SearchResult(book_move, 0.0, 0, 0, from_book=True)

        self.nodes = 0
        self.deadline = time.time() + self.time_limit if self.time_limit else None
        best_move = legal[0]
        best_value = -math.inf
        completed_depth = 0

        try:
            for current_depth in range(1, self.depth + 1):
                value, move = self._root_search(board, current_depth)
                completed_depth = current_depth
                if move is not None:
                    best_move = move
                    best_value = value
        except SearchTimeout:
            pass

        return SearchResult(best_move, best_value, completed_depth, self.nodes)

    def _root_search(self, board: ChessBoard, depth: int) -> tuple[int, Optional[Move]]:
        alpha = -CHECKMATE_SCORE
        beta = CHECKMATE_SCORE
        best_value = -CHECKMATE_SCORE
        best_move = None
        tt_move = self.tt.get(board.position_key()).best_move if board.position_key() in self.tt else None

        for move in self._ordered_moves(board, board.legal_moves(), ply=0, tt_move=tt_move):
            self._check_time()
            board.make_move(move)
            value = -self._negamax(board, depth - 1, -beta, -alpha, ply=1)
            board.unmake_move()
            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, value)

        self.tt[board.position_key()] = TTEntry(depth, best_value, EXACT, best_move)
        return best_value, best_move

    def _negamax(self, board: ChessBoard, depth: int, alpha: int, beta: int, ply: int) -> int:
        self._check_time()
        self.nodes += 1

        terminal = self._terminal_value(board, ply)
        if terminal is not None:
            return terminal
        if depth <= 0:
            return self._quiescence(board, alpha, beta, self.quiescence_depth, ply)

        key = board.position_key()
        alpha_original = alpha
        tt_entry = self.tt.get(key)
        tt_move = tt_entry.best_move if tt_entry else None
        if tt_entry and tt_entry.depth >= depth:
            if tt_entry.flag == EXACT:
                return tt_entry.value
            if tt_entry.flag == LOWER:
                alpha = max(alpha, tt_entry.value)
            elif tt_entry.flag == UPPER:
                beta = min(beta, tt_entry.value)
            if alpha >= beta:
                return tt_entry.value

        best_value = -CHECKMATE_SCORE
        best_move = None
        legal_moves = board.legal_moves()
        for move in self._ordered_moves(board, legal_moves, ply=ply, tt_move=tt_move):
            board.make_move(move)
            extension = 1 if depth == 1 and ply < 6 and board.is_in_check(board.turn) else 0
            value = -self._negamax(board, depth - 1 + extension, -beta, -alpha, ply + 1)
            board.unmake_move()

            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, value)
            if alpha >= beta:
                self._record_cutoff(board, move, depth, ply)
                break

        flag = EXACT
        if best_value <= alpha_original:
            flag = UPPER
        elif best_value >= beta:
            flag = LOWER
        self.tt[key] = TTEntry(depth, best_value, flag, best_move)
        return best_value

    def _quiescence(self, board: ChessBoard, alpha: int, beta: int, depth: int, ply: int) -> int:
        self._check_time()
        self.nodes += 1

        terminal = self._terminal_value(board, ply)
        if terminal is not None:
            return terminal

        stand_pat = self._evaluate_relative(board)
        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)
        if depth <= 0:
            return alpha

        moves = [move for move in board.legal_moves() if self._is_tactical(board, move)]
        for move in self._ordered_moves(board, moves, ply=ply, tt_move=None):
            board.make_move(move)
            value = -self._quiescence(board, -beta, -alpha, depth - 1, ply + 1)
            board.unmake_move()
            if value >= beta:
                return beta
            alpha = max(alpha, value)
        return alpha

    def _terminal_or_eval(self, board: ChessBoard, ply: int) -> int:
        terminal = self._terminal_value(board, ply)
        return terminal if terminal is not None else self._evaluate_relative(board)

    def _terminal_value(self, board: ChessBoard, ply: int) -> Optional[int]:
        status = board.game_status()
        if status.state == "checkmate":
            return -CHECKMATE_SCORE + ply
        if status.is_over:
            return 0
        return None

    def _evaluate_relative(self, board: ChessBoard) -> int:
        if self.eval_mode == "classical":
            return relative_evaluation(board)

        classical = evaluate_board(board)
        neural = self._neural_centipawns(board)
        if self.eval_mode == "neural":
            white_score = neural
        else:
            white_score = int(0.85 * classical + 0.15 * neural)
        return white_score if board.turn == WHITE else -white_score

    def _neural_centipawns(self, board: ChessBoard) -> int:
        if self.model is None:
            return 0
        from model import encode_board

        import numpy as np

        tensor = encode_board(board)[np.newaxis, ...]
        value = float(self.model.predict(tensor, verbose=0)[0, 0])
        return int(max(-1200, min(1200, value * 1200)))

    def _ordered_moves(
        self,
        board: ChessBoard,
        moves: list[Move],
        ply: int,
        tt_move: Optional[Move],
    ) -> list[Move]:
        return sorted(moves, key=lambda move: self._move_score(board, move, ply, tt_move), reverse=True)

    def _move_score(self, board: ChessBoard, move: Move, ply: int, tt_move: Optional[Move]) -> int:
        if tt_move == move:
            return 10_000_000

        moving = board.board[move.from_row][move.from_col]
        target = board.board[move.to_row][move.to_col]
        score = 0

        if move.promotion:
            score += 900_000 + abs(PIECE_VALUES[move.promotion])
        if move.is_castling:
            score += 6_000
        if move.is_en_passant:
            score += 120_000
        elif target != ".":
            score += 100_000 + 10 * abs(PIECE_VALUES[target]) - abs(PIECE_VALUES[moving])
        else:
            if move in self.killers.get(ply, []):
                score += 80_000
            score += self.history.get(self._history_key(move), 0)

        board.make_move(move)
        gives_check = board.is_in_check(board.turn)
        board.unmake_move()
        if gives_check:
            score += 30_000
        return score

    def _record_cutoff(self, board: ChessBoard, move: Move, depth: int, ply: int) -> None:
        if self._is_capture_or_promotion(board, move):
            return
        killers = self.killers.setdefault(ply, [])
        if move not in killers:
            killers.insert(0, move)
            del killers[2:]
        key = self._history_key(move)
        self.history[key] = self.history.get(key, 0) + depth * depth

    def _history_key(self, move: Move) -> tuple[int, int, int, int, Optional[str]]:
        return (move.from_row, move.from_col, move.to_row, move.to_col, move.promotion)

    def _is_tactical(self, board: ChessBoard, move: Move) -> bool:
        if self._is_capture_or_promotion(board, move):
            return True
        board.make_move(move)
        gives_check = board.is_in_check(board.turn)
        board.unmake_move()
        return gives_check

    def _is_capture_or_promotion(self, board: ChessBoard, move: Move) -> bool:
        return move.promotion is not None or move.is_en_passant or board.board[move.to_row][move.to_col] != "."

    def _check_time(self) -> None:
        if self.deadline is not None and time.time() >= self.deadline:
            raise SearchTimeout
