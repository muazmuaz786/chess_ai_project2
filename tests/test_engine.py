import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from engine import ChessBoard, legal_move_from_uci
from perft import perft


class EngineRulesTest(unittest.TestCase):
    def play(self, board, *moves):
        for uci in moves:
            board.make_move(legal_move_from_uci(board, uci))

    def test_start_position_has_20_legal_moves(self):
        board = ChessBoard()
        self.assertEqual(len(board.legal_moves()), 20)

    def test_start_position_perft(self):
        board = ChessBoard()
        self.assertEqual(perft(board, 1), 20)
        self.assertEqual(perft(board, 2), 400)
        self.assertEqual(perft(board, 3), 8902)

    def test_make_unmake_restores_fen(self):
        board = ChessBoard()
        original = board.to_fen()
        move = legal_move_from_uci(board, "e2e4")
        board.make_move(move)
        board.unmake_move()
        self.assertEqual(board.to_fen(), original)

    def test_en_passant(self):
        board = ChessBoard()
        self.play(board, "e2e4", "a7a6", "e4e5", "d7d5")
        move = legal_move_from_uci(board, "e5d6")
        self.assertTrue(move.is_en_passant)
        board.make_move(move)
        self.assertEqual(board.board[2][3], "P")
        self.assertEqual(board.board[3][3], ".")

    def test_castling(self):
        board = ChessBoard("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        king_side = legal_move_from_uci(board, "e1g1")
        queen_side = legal_move_from_uci(board, "e1c1")
        self.assertTrue(king_side.is_castling)
        self.assertTrue(queen_side.is_castling)
        board.make_move(king_side)
        self.assertEqual(board.board[7][6], "K")
        self.assertEqual(board.board[7][5], "R")

    def test_fools_mate_checkmate(self):
        board = ChessBoard()
        self.play(board, "f2f3", "e7e5", "g2g4", "d8h4")
        status = board.game_status()
        self.assertEqual(status.state, "checkmate")
        self.assertEqual(status.winner, "b")

    def test_stalemate(self):
        board = ChessBoard("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertEqual(board.game_status().state, "stalemate")

    def test_promotion_choices(self):
        board = ChessBoard("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        promotions = [move for move in board.legal_moves() if move.from_row == 1 and move.from_col == 0]
        self.assertEqual({move.promotion for move in promotions}, {"Q", "R", "B", "N"})


if __name__ == "__main__":
    unittest.main()
