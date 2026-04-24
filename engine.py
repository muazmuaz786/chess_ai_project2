from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


WHITE = "w"
BLACK = "b"
FILES = "abcdefgh"
RANKS = "87654321"
STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


PIECE_VALUES = {
    "P": 100,
    "N": 320,
    "B": 330,
    "R": 500,
    "Q": 900,
    "K": 0,
    "p": -100,
    "n": -320,
    "b": -330,
    "r": -500,
    "q": -900,
    "k": 0,
}


def opponent(color: str) -> str:
    return BLACK if color == WHITE else WHITE


def color_of(piece: str) -> Optional[str]:
    if piece == ".":
        return None
    return WHITE if piece.isupper() else BLACK


def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < 8 and 0 <= col < 8


def square_name(row: int, col: int) -> str:
    return f"{FILES[col]}{8 - row}"


def parse_square(square: str) -> Tuple[int, int]:
    if len(square) != 2 or square[0] not in FILES or square[1] not in "12345678":
        raise ValueError(f"Invalid square: {square}")
    return 8 - int(square[1]), FILES.index(square[0])


@dataclass(frozen=True)
class Move:
    from_row: int
    from_col: int
    to_row: int
    to_col: int
    promotion: Optional[str] = None
    is_en_passant: bool = False
    is_castling: bool = False

    def to_uci(self) -> str:
        suffix = self.promotion.lower() if self.promotion else ""
        return f"{square_name(self.from_row, self.from_col)}{square_name(self.to_row, self.to_col)}{suffix}"

    def __str__(self) -> str:
        return self.to_uci()


@dataclass
class MoveRecord:
    move: Move
    piece: str
    captured: str
    captured_square: Tuple[int, int]
    castling_rights: str
    en_passant: Optional[Tuple[int, int]]
    halfmove_clock: int
    fullmove_number: int


@dataclass
class GameStatus:
    state: str
    winner: Optional[str] = None
    reason: str = ""

    @property
    def is_over(self) -> bool:
        return self.state in {
            "checkmate",
            "stalemate",
            "fifty_move",
            "insufficient_material",
            "threefold_repetition",
        }


class ChessBoard:
    """Manual chess board, move generator, and rules implementation."""

    def __init__(self, fen: str = STARTING_FEN):
        other = self.from_fen(fen)
        self.board = other.board
        self.turn = other.turn
        self.castling_rights = other.castling_rights
        self.en_passant = other.en_passant
        self.halfmove_clock = other.halfmove_clock
        self.fullmove_number = other.fullmove_number
        self.move_history = other.move_history
        self.position_counts = other.position_counts

    @classmethod
    def from_fen(cls, fen: str) -> "ChessBoard":
        obj = cls.__new__(cls)
        parts = fen.strip().split()
        if len(parts) != 6:
            raise ValueError(f"FEN must have 6 fields: {fen}")

        rows = parts[0].split("/")
        if len(rows) != 8:
            raise ValueError(f"FEN must contain 8 rows: {fen}")

        board: List[List[str]] = []
        for row_text in rows:
            row: List[str] = []
            for char in row_text:
                if char.isdigit():
                    row.extend(["."] * int(char))
                elif char in "PNBRQKpnbrqk":
                    row.append(char)
                else:
                    raise ValueError(f"Invalid FEN piece: {char}")
            if len(row) != 8:
                raise ValueError(f"FEN row must contain 8 squares: {row_text}")
            board.append(row)

        obj.board = board
        obj.turn = parts[1]
        obj.castling_rights = "" if parts[2] == "-" else "".join(ch for ch in "KQkq" if ch in parts[2])
        obj.en_passant = None if parts[3] == "-" else parse_square(parts[3])
        obj.halfmove_clock = int(parts[4])
        obj.fullmove_number = int(parts[5])
        obj.move_history: List[MoveRecord] = []
        obj.position_counts: Dict[str, int] = {}
        obj.position_counts[obj.position_key()] = 1
        return obj

    def copy(self) -> "ChessBoard":
        clone = ChessBoard.from_fen(self.to_fen())
        clone.position_counts = dict(self.position_counts)
        return clone

    def to_fen(self) -> str:
        rows = []
        for row in self.board:
            empty = 0
            text = ""
            for piece in row:
                if piece == ".":
                    empty += 1
                else:
                    if empty:
                        text += str(empty)
                        empty = 0
                    text += piece
            if empty:
                text += str(empty)
            rows.append(text)

        castling = self.castling_rights or "-"
        ep = "-" if self.en_passant is None else square_name(*self.en_passant)
        return f"{'/'.join(rows)} {self.turn} {castling} {ep} {self.halfmove_clock} {self.fullmove_number}"

    def position_key(self) -> str:
        rows = ["".join(row) for row in self.board]
        ep = "-" if self.en_passant is None else square_name(*self.en_passant)
        return f"{'/'.join(rows)} {self.turn} {self.castling_rights or '-'} {ep}"

    def piece_at(self, row: int, col: int) -> str:
        return self.board[row][col]

    def king_square(self, color: str) -> Tuple[int, int]:
        target = "K" if color == WHITE else "k"
        for row in range(8):
            for col in range(8):
                if self.board[row][col] == target:
                    return row, col
        raise ValueError(f"Missing {'white' if color == WHITE else 'black'} king")

    def is_in_check(self, color: Optional[str] = None) -> bool:
        color = color or self.turn
        row, col = self.king_square(color)
        return self.is_square_attacked(row, col, opponent(color))

    def is_square_attacked(self, row: int, col: int, by_color: str) -> bool:
        pawn = "P" if by_color == WHITE else "p"
        pawn_source_row = row + (1 if by_color == WHITE else -1)
        for dc in (-1, 1):
            source_col = col + dc
            if in_bounds(pawn_source_row, source_col) and self.board[pawn_source_row][source_col] == pawn:
                return True

        knight = "N" if by_color == WHITE else "n"
        for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
            rr, cc = row + dr, col + dc
            if in_bounds(rr, cc) and self.board[rr][cc] == knight:
                return True

        bishop, rook, queen = (
            ("B", "R", "Q") if by_color == WHITE else ("b", "r", "q")
        )
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            if self._ray_attacked(row, col, dr, dc, {bishop, queen}):
                return True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if self._ray_attacked(row, col, dr, dc, {rook, queen}):
                return True

        king = "K" if by_color == WHITE else "k"
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = row + dr, col + dc
                if in_bounds(rr, cc) and self.board[rr][cc] == king:
                    return True
        return False

    def _ray_attacked(self, row: int, col: int, dr: int, dc: int, attackers: set[str]) -> bool:
        rr, cc = row + dr, col + dc
        while in_bounds(rr, cc):
            piece = self.board[rr][cc]
            if piece != ".":
                return piece in attackers
            rr += dr
            cc += dc
        return False

    def legal_moves(self) -> List[Move]:
        moves: List[Move] = []
        for move in self.pseudo_legal_moves():
            self.make_move(move)
            mover = opponent(self.turn)
            if not self.is_in_check(mover):
                moves.append(move)
            self.unmake_move()
        return moves

    def pseudo_legal_moves(self) -> Iterable[Move]:
        for row in range(8):
            for col in range(8):
                piece = self.board[row][col]
                if piece == "." or color_of(piece) != self.turn:
                    continue
                lower = piece.lower()
                if lower == "p":
                    yield from self._pawn_moves(row, col, piece)
                elif lower == "n":
                    yield from self._knight_moves(row, col)
                elif lower == "b":
                    yield from self._slider_moves(row, col, ((-1, -1), (-1, 1), (1, -1), (1, 1)))
                elif lower == "r":
                    yield from self._slider_moves(row, col, ((-1, 0), (1, 0), (0, -1), (0, 1)))
                elif lower == "q":
                    yield from self._slider_moves(
                        row,
                        col,
                        ((-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)),
                    )
                elif lower == "k":
                    yield from self._king_moves(row, col)

    def _pawn_moves(self, row: int, col: int, piece: str) -> Iterable[Move]:
        direction = -1 if piece.isupper() else 1
        start_row = 6 if piece.isupper() else 1
        promotion_row = 0 if piece.isupper() else 7
        promotions = ("Q", "R", "B", "N") if piece.isupper() else ("q", "r", "b", "n")

        one_row = row + direction
        if in_bounds(one_row, col) and self.board[one_row][col] == ".":
            if one_row == promotion_row:
                for promotion in promotions:
                    yield Move(row, col, one_row, col, promotion=promotion)
            else:
                yield Move(row, col, one_row, col)
                two_row = row + 2 * direction
                if row == start_row and self.board[two_row][col] == ".":
                    yield Move(row, col, two_row, col)

        enemy_pawn = "p" if piece.isupper() else "P"
        for dc in (-1, 1):
            target_row, target_col = row + direction, col + dc
            if not in_bounds(target_row, target_col):
                continue
            target = self.board[target_row][target_col]
            if target != "." and color_of(target) == opponent(self.turn):
                if target_row == promotion_row:
                    for promotion in promotions:
                        yield Move(row, col, target_row, target_col, promotion=promotion)
                else:
                    yield Move(row, col, target_row, target_col)
            elif self.en_passant == (target_row, target_col) and self.board[row][target_col] == enemy_pawn:
                yield Move(row, col, target_row, target_col, is_en_passant=True)

    def _knight_moves(self, row: int, col: int) -> Iterable[Move]:
        for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
            rr, cc = row + dr, col + dc
            if self._can_land(rr, cc):
                yield Move(row, col, rr, cc)

    def _slider_moves(self, row: int, col: int, directions: Iterable[Tuple[int, int]]) -> Iterable[Move]:
        for dr, dc in directions:
            rr, cc = row + dr, col + dc
            while in_bounds(rr, cc):
                target = self.board[rr][cc]
                if target == ".":
                    yield Move(row, col, rr, cc)
                else:
                    if color_of(target) == opponent(self.turn):
                        yield Move(row, col, rr, cc)
                    break
                rr += dr
                cc += dc

    def _king_moves(self, row: int, col: int) -> Iterable[Move]:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = row + dr, col + dc
                if self._can_land(rr, cc):
                    yield Move(row, col, rr, cc)
        yield from self._castling_moves(row, col)

    def _castling_moves(self, row: int, col: int) -> Iterable[Move]:
        if self.is_in_check(self.turn):
            return

        if self.turn == WHITE and (row, col) == (7, 4):
            if "K" in self.castling_rights and self.board[7][7] == "R" and self._castle_clear_and_safe(7, (5, 6)):
                yield Move(7, 4, 7, 6, is_castling=True)
            if (
                "Q" in self.castling_rights
                and self.board[7][0] == "R"
                and self.board[7][1] == "."
                and self._castle_clear_and_safe(7, (3, 2))
            ):
                yield Move(7, 4, 7, 2, is_castling=True)
        elif self.turn == BLACK and (row, col) == (0, 4):
            if "k" in self.castling_rights and self.board[0][7] == "r" and self._castle_clear_and_safe(0, (5, 6)):
                yield Move(0, 4, 0, 6, is_castling=True)
            if (
                "q" in self.castling_rights
                and self.board[0][0] == "r"
                and self.board[0][1] == "."
                and self._castle_clear_and_safe(0, (3, 2))
            ):
                yield Move(0, 4, 0, 2, is_castling=True)

    def _castle_clear_and_safe(self, row: int, cols: Tuple[int, int]) -> bool:
        enemy = opponent(self.turn)
        return all(self.board[row][col] == "." for col in cols) and all(
            not self.is_square_attacked(row, col, enemy) for col in cols
        )

    def _can_land(self, row: int, col: int) -> bool:
        return in_bounds(row, col) and color_of(self.board[row][col]) != self.turn

    def make_move(self, move: Move) -> None:
        piece = self.board[move.from_row][move.from_col]
        captured_square = (move.to_row, move.to_col)
        captured = self.board[move.to_row][move.to_col]

        if move.is_en_passant:
            captured_square = (move.from_row, move.to_col)
            captured = self.board[captured_square[0]][captured_square[1]]

        record = MoveRecord(
            move=move,
            piece=piece,
            captured=captured,
            captured_square=captured_square,
            castling_rights=self.castling_rights,
            en_passant=self.en_passant,
            halfmove_clock=self.halfmove_clock,
            fullmove_number=self.fullmove_number,
        )
        self.move_history.append(record)

        self.board[move.from_row][move.from_col] = "."
        if move.is_en_passant:
            self.board[captured_square[0]][captured_square[1]] = "."

        placed_piece = move.promotion if move.promotion else piece
        self.board[move.to_row][move.to_col] = placed_piece

        if move.is_castling:
            self._move_castling_rook(move)

        self._update_castling_rights(piece, move, captured, captured_square)

        if piece.lower() == "p" and abs(move.to_row - move.from_row) == 2:
            skipped_row = (move.from_row + move.to_row) // 2
            self.en_passant = (skipped_row, move.from_col)
        else:
            self.en_passant = None

        if piece.lower() == "p" or captured != ".":
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1

        if self.turn == BLACK:
            self.fullmove_number += 1
        self.turn = opponent(self.turn)
        key = self.position_key()
        self.position_counts[key] = self.position_counts.get(key, 0) + 1

    def unmake_move(self) -> None:
        current_key = self.position_key()
        if current_key in self.position_counts:
            self.position_counts[current_key] -= 1
            if self.position_counts[current_key] <= 0:
                del self.position_counts[current_key]

        record = self.move_history.pop()
        move = record.move
        self.turn = opponent(self.turn)
        self.castling_rights = record.castling_rights
        self.en_passant = record.en_passant
        self.halfmove_clock = record.halfmove_clock
        self.fullmove_number = record.fullmove_number

        self.board[move.from_row][move.from_col] = record.piece

        if move.is_castling:
            self.board[move.to_row][move.to_col] = "."
            self._unmove_castling_rook(move)
        elif move.is_en_passant:
            self.board[move.to_row][move.to_col] = "."
            self.board[record.captured_square[0]][record.captured_square[1]] = record.captured
        else:
            self.board[move.to_row][move.to_col] = record.captured

    def _move_castling_rook(self, move: Move) -> None:
        row = move.from_row
        if move.to_col == 6:
            rook_from, rook_to = 7, 5
        else:
            rook_from, rook_to = 0, 3
        self.board[row][rook_to] = self.board[row][rook_from]
        self.board[row][rook_from] = "."

    def _unmove_castling_rook(self, move: Move) -> None:
        row = move.from_row
        if move.to_col == 6:
            rook_from, rook_to = 7, 5
        else:
            rook_from, rook_to = 0, 3
        self.board[row][rook_from] = self.board[row][rook_to]
        self.board[row][rook_to] = "."

    def _update_castling_rights(
        self, piece: str, move: Move, captured: str, captured_square: Tuple[int, int]
    ) -> None:
        rights = self.castling_rights
        if piece == "K":
            rights = rights.replace("K", "").replace("Q", "")
        elif piece == "k":
            rights = rights.replace("k", "").replace("q", "")
        elif piece == "R":
            if (move.from_row, move.from_col) == (7, 0):
                rights = rights.replace("Q", "")
            elif (move.from_row, move.from_col) == (7, 7):
                rights = rights.replace("K", "")
        elif piece == "r":
            if (move.from_row, move.from_col) == (0, 0):
                rights = rights.replace("q", "")
            elif (move.from_row, move.from_col) == (0, 7):
                rights = rights.replace("k", "")

        if captured == "R":
            if captured_square == (7, 0):
                rights = rights.replace("Q", "")
            elif captured_square == (7, 7):
                rights = rights.replace("K", "")
        elif captured == "r":
            if captured_square == (0, 0):
                rights = rights.replace("q", "")
            elif captured_square == (0, 7):
                rights = rights.replace("k", "")

        self.castling_rights = "".join(ch for ch in "KQkq" if ch in rights)

    def game_status(self) -> GameStatus:
        legal = self.legal_moves()
        in_check = self.is_in_check(self.turn)
        if not legal:
            if in_check:
                return GameStatus("checkmate", winner=opponent(self.turn), reason="king is in check with no legal moves")
            return GameStatus("stalemate", reason="side to move has no legal moves")
        if self.halfmove_clock >= 100:
            return GameStatus("fifty_move", reason="fifty-move rule")
        if self.has_insufficient_material():
            return GameStatus("insufficient_material", reason="neither side has mating material")
        if self.position_counts.get(self.position_key(), 0) >= 3:
            return GameStatus("threefold_repetition", reason="same position occurred three times")
        if in_check:
            return GameStatus("check", reason="king is in check")
        return GameStatus("ongoing")

    def has_insufficient_material(self) -> bool:
        pieces = []
        for row in range(8):
            for col in range(8):
                piece = self.board[row][col]
                if piece != "." and piece.lower() != "k":
                    pieces.append((piece, row, col))

        if not pieces:
            return True
        if len(pieces) == 1 and pieces[0][0].lower() in {"b", "n"}:
            return True
        if all(piece.lower() == "b" for piece, _, _ in pieces):
            colors = {(row + col) % 2 for _, row, col in pieces}
            return len(colors) == 1
        return False

    def material_score(self) -> int:
        return sum(PIECE_VALUES.get(piece, 0) for row in self.board for piece in row)


def move_to_san(board: ChessBoard, move: Move) -> str:
    piece = board.board[move.from_row][move.from_col]
    target = board.board[move.to_row][move.to_col]
    capture = target != "." or move.is_en_passant

    if move.is_castling:
        san = "O-O" if move.to_col == 6 else "O-O-O"
    elif piece.lower() == "p":
        san = ""
        if capture:
            san += FILES[move.from_col] + "x"
        san += square_name(move.to_row, move.to_col)
        if move.promotion:
            san += f"={move.promotion.upper()}"
    else:
        san = piece.upper()
        san += _disambiguation(board, move, piece)
        if capture:
            san += "x"
        san += square_name(move.to_row, move.to_col)

    board.make_move(move)
    status = board.game_status()
    if status.state == "checkmate":
        san += "#"
    elif board.is_in_check(board.turn):
        san += "+"
    board.unmake_move()
    return san


def _disambiguation(board: ChessBoard, move: Move, piece: str) -> str:
    conflicts = []
    for other in board.legal_moves():
        if other == move:
            continue
        if other.to_row != move.to_row or other.to_col != move.to_col:
            continue
        if board.board[other.from_row][other.from_col] == piece:
            conflicts.append(other)

    if not conflicts:
        return ""

    same_file = any(other.from_col == move.from_col for other in conflicts)
    same_rank = any(other.from_row == move.from_row for other in conflicts)
    if not same_file:
        return FILES[move.from_col]
    if not same_rank:
        return str(8 - move.from_row)
    return square_name(move.from_row, move.from_col)


def normalize_san(san: str) -> str:
    text = san.strip()
    text = text.replace("0", "O")
    text = text.replace("e.p.", "").replace("ep", "")
    while text and text[-1] in "+#?!":
        text = text[:-1]
    return text


def legal_move_from_uci(board: ChessBoard, uci: str) -> Move:
    text = uci.strip()
    if len(text) not in (4, 5):
        raise ValueError(f"Invalid UCI move: {uci}")
    from_row, from_col = parse_square(text[:2])
    to_row, to_col = parse_square(text[2:4])
    promotion = text[4].lower() if len(text) == 5 else None
    for move in board.legal_moves():
        if (
            move.from_row == from_row
            and move.from_col == from_col
            and move.to_row == to_row
            and move.to_col == to_col
        ):
            if promotion is None or (move.promotion and move.promotion.lower() == promotion):
                return move
    raise ValueError(f"Illegal UCI move in current position: {uci}")


def legal_move_from_san(board: ChessBoard, san: str) -> Move:
    wanted = normalize_san(san)
    if len(wanted) in (4, 5) and wanted[0] in FILES and wanted[2] in FILES:
        return legal_move_from_uci(board, wanted)

    if wanted in {"O-O", "O-O-O"}:
        target_col = 6 if wanted == "O-O" else 2
        for move in board.legal_moves():
            if move.is_castling and move.to_col == target_col:
                return move

    base = wanted
    promotion = None
    if "=" in base:
        base, promotion_text = base.split("=", 1)
        if promotion_text:
            promotion = promotion_text[0].upper()
    elif len(base) >= 3 and base[-1] in "QRBN" and base[-3] in FILES and base[-2] in "12345678":
        promotion = base[-1]
        base = base[:-1]

    if len(base) >= 2 and base[-2] in FILES and base[-1] in "12345678":
        to_row, to_col = parse_square(base[-2:])
        prefix = base[:-2]
        piece_letter = "P"
        if prefix and prefix[0] in "KQRBN":
            piece_letter = prefix[0]
            prefix = prefix[1:]
        disambiguation = prefix.replace("x", "")

        candidates = []
        for move in board.legal_moves():
            piece = board.board[move.from_row][move.from_col]
            if piece == "." or piece.upper() != piece_letter:
                continue
            if move.to_row != to_row or move.to_col != to_col:
                continue
            if promotion and (not move.promotion or move.promotion.upper() != promotion):
                continue
            if not promotion and move.promotion:
                continue
            if disambiguation and not _san_disambiguation_matches(move, disambiguation):
                continue
            candidates.append(move)

        if len(candidates) == 1:
            return candidates[0]

    for move in board.legal_moves():
        if normalize_san(move_to_san(board, move)) == wanted:
            return move
    raise ValueError(f"Illegal SAN move in current position: {san}")


def _san_disambiguation_matches(move: Move, text: str) -> bool:
    if len(text) == 1:
        if text in FILES:
            return move.from_col == FILES.index(text)
        if text in "12345678":
            return move.from_row == 8 - int(text)
    if len(text) == 2 and text[0] in FILES and text[1] in "12345678":
        return (move.from_row, move.from_col) == parse_square(text)
    return False
