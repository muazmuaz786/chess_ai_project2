from __future__ import annotations

from engine import BLACK, WHITE, ChessBoard, PIECE_VALUES, color_of, in_bounds, opponent


CHECKMATE_SCORE = 100_000


PST = {
    "P": [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [80, 80, 80, 80, 80, 80, 80, 80],
        [30, 35, 40, 50, 50, 40, 35, 30],
        [12, 16, 24, 35, 35, 24, 16, 12],
        [4, 8, 14, 28, 28, 14, 8, 4],
        [2, 4, 6, -8, -8, 6, 4, 2],
        [0, 0, 0, -20, -20, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ],
    "N": [
        [-70, -45, -30, -25, -25, -30, -45, -70],
        [-45, -20, 5, 10, 10, 5, -20, -45],
        [-30, 10, 25, 35, 35, 25, 10, -30],
        [-25, 15, 35, 45, 45, 35, 15, -25],
        [-25, 10, 30, 42, 42, 30, 10, -25],
        [-30, 5, 18, 28, 28, 18, 5, -30],
        [-45, -20, 0, 5, 5, 0, -20, -45],
        [-70, -45, -30, -25, -25, -30, -45, -70],
    ],
    "B": [
        [-35, -20, -15, -10, -10, -15, -20, -35],
        [-20, 8, 0, 0, 0, 0, 8, -20],
        [-15, 12, 18, 24, 24, 18, 12, -15],
        [-10, 8, 24, 32, 32, 24, 8, -10],
        [-10, 12, 22, 32, 32, 22, 12, -10],
        [-15, 14, 18, 22, 22, 18, 14, -15],
        [-20, 10, 8, 8, 8, 8, 10, -20],
        [-35, -20, -15, -10, -10, -15, -20, -35],
    ],
    "R": [
        [8, 12, 16, 20, 20, 16, 12, 8],
        [28, 32, 32, 35, 35, 32, 32, 28],
        [-5, 0, 4, 8, 8, 4, 0, -5],
        [-8, -2, 0, 4, 4, 0, -2, -8],
        [-8, -2, 0, 4, 4, 0, -2, -8],
        [-8, -2, 0, 4, 4, 0, -2, -8],
        [-8, -2, 0, 4, 4, 0, -2, -8],
        [0, 0, 8, 12, 12, 8, 0, 0],
    ],
    "Q": [
        [-25, -15, -10, -5, -5, -10, -15, -25],
        [-15, 0, 8, 8, 8, 8, 0, -15],
        [-10, 8, 12, 15, 15, 12, 8, -10],
        [-5, 8, 15, 18, 18, 15, 8, -5],
        [-5, 8, 15, 18, 18, 15, 8, -5],
        [-10, 8, 12, 15, 15, 12, 8, -10],
        [-15, 0, 8, 8, 8, 8, 0, -15],
        [-25, -15, -10, -5, -5, -10, -15, -25],
    ],
    "K_MID": [
        [-35, -45, -45, -55, -55, -45, -45, -35],
        [-35, -45, -45, -55, -55, -45, -45, -35],
        [-35, -45, -50, -60, -60, -50, -45, -35],
        [-40, -50, -55, -70, -70, -55, -50, -40],
        [-45, -55, -60, -75, -75, -60, -55, -45],
        [-25, -30, -35, -45, -45, -35, -30, -25],
        [20, 18, 0, -10, -10, 0, 18, 20],
        [35, 45, 25, 0, 0, 25, 45, 35],
    ],
    "K_END": [
        [-65, -45, -35, -25, -25, -35, -45, -65],
        [-45, -20, -10, 0, 0, -10, -20, -45],
        [-35, -10, 18, 28, 28, 18, -10, -35],
        [-25, 0, 28, 42, 42, 28, 0, -25],
        [-25, 0, 28, 42, 42, 28, 0, -25],
        [-35, -10, 18, 28, 28, 18, -10, -35],
        [-45, -20, -10, 0, 0, -10, -20, -45],
        [-65, -45, -35, -25, -25, -35, -45, -65],
    ],
}

PHASE_WEIGHTS = {"n": 1, "b": 1, "r": 2, "q": 4}
MAX_PHASE = 24


def evaluate_board(board: ChessBoard) -> int:
    """Return a centipawn score from White's perspective."""
    score = 0
    phase = game_phase(board)
    white_bishops = 0
    black_bishops = 0
    white_pawns_by_file = [0] * 8
    black_pawns_by_file = [0] * 8

    for row in range(8):
        for col in range(8):
            piece = board.board[row][col]
            if piece == ".":
                continue

            sign = 1 if piece.isupper() else -1
            upper = piece.upper()
            score += PIECE_VALUES[piece]
            score += sign * piece_square_value(upper, row, col, piece.isupper(), phase)

            if piece == "B":
                white_bishops += 1
            elif piece == "b":
                black_bishops += 1
            elif piece == "P":
                white_pawns_by_file[col] += 1
            elif piece == "p":
                black_pawns_by_file[col] += 1

    if white_bishops >= 2:
        score += 35
    if black_bishops >= 2:
        score -= 35

    score += evaluate_pawn_structure(board, WHITE, white_pawns_by_file, black_pawns_by_file)
    score -= evaluate_pawn_structure(board, BLACK, black_pawns_by_file, white_pawns_by_file)
    score += evaluate_rooks(board)
    score += evaluate_king_safety(board, WHITE, phase)
    score -= evaluate_king_safety(board, BLACK, phase)
    score += evaluate_mobility(board)
    score += 12 if board.turn == WHITE else -12
    return score


def game_phase(board: ChessBoard) -> float:
    phase = 0
    for row in board.board:
        for piece in row:
            phase += PHASE_WEIGHTS.get(piece.lower(), 0)
    return min(1.0, phase / MAX_PHASE)


def piece_square_value(piece: str, row: int, col: int, is_white: bool, phase: float) -> int:
    table_row = row if is_white else 7 - row
    if piece == "K":
        mid = PST["K_MID"][table_row][col]
        end = PST["K_END"][table_row][col]
        return int(mid * phase + end * (1.0 - phase))
    return PST[piece][table_row][col]


def evaluate_pawn_structure(
    board: ChessBoard,
    color: str,
    own_files: list[int],
    enemy_files: list[int],
) -> int:
    score = 0
    pawn = "P" if color == WHITE else "p"
    direction = -1 if color == WHITE else 1

    for file_index, count in enumerate(own_files):
        if count > 1:
            score -= 14 * (count - 1)

    for row in range(8):
        for col in range(8):
            if board.board[row][col] != pawn:
                continue
            adjacent_files = [file_index for file_index in (col - 1, col + 1) if 0 <= file_index < 8]
            if not any(own_files[file_index] for file_index in adjacent_files):
                score -= 12
            if is_passed_pawn(board, row, col, color):
                rank_from_home = 6 - row if color == WHITE else row - 1
                score += 18 + max(0, rank_from_home) * 18
            if any(
                in_bounds(row - direction, side_col) and board.board[row - direction][side_col] == pawn
                for side_col in adjacent_files
            ):
                score += 8
            if enemy_files[col] == 0 and own_files[col] == 1:
                score += 6
    return score


def is_passed_pawn(board: ChessBoard, row: int, col: int, color: str) -> bool:
    enemy_pawn = "p" if color == WHITE else "P"
    direction = -1 if color == WHITE else 1
    rr = row + direction
    while in_bounds(rr, col):
        for cc in (col - 1, col, col + 1):
            if in_bounds(rr, cc) and board.board[rr][cc] == enemy_pawn:
                return False
        rr += direction
    return True


def evaluate_rooks(board: ChessBoard) -> int:
    score = 0
    for row in range(8):
        for col in range(8):
            piece = board.board[row][col]
            if piece not in {"R", "r"}:
                continue
            own_pawn = "P" if piece == "R" else "p"
            enemy_pawn = "p" if piece == "R" else "P"
            file_pieces = [board.board[r][col] for r in range(8)]
            sign = 1 if piece == "R" else -1
            if own_pawn not in file_pieces and enemy_pawn not in file_pieces:
                score += sign * 22
            elif own_pawn not in file_pieces:
                score += sign * 12
            if (piece == "R" and row == 1) or (piece == "r" and row == 6):
                score += sign * 18
    return score


def evaluate_king_safety(board: ChessBoard, color: str, phase: float) -> int:
    if phase < 0.35:
        return 0
    king_row, king_col = board.king_square(color)
    own_pawn = "P" if color == WHITE else "p"
    shield_row = king_row + (1 if color == WHITE else -1)
    score = 0

    if king_col in {0, 1, 6, 7}:
        score += 18
    elif king_col in {3, 4}:
        score -= 28

    for col in (king_col - 1, king_col, king_col + 1):
        if not in_bounds(shield_row, col):
            continue
        if board.board[shield_row][col] == own_pawn:
            score += 10
        else:
            score -= 8

    enemy = opponent(color)
    danger = 0
    for row in range(max(0, king_row - 1), min(8, king_row + 2)):
        for col in range(max(0, king_col - 1), min(8, king_col + 2)):
            if board.is_square_attacked(row, col, enemy):
                danger += 1
    score -= danger * 7
    return score


def evaluate_mobility(board: ChessBoard) -> int:
    original_turn = board.turn
    try:
        board.turn = WHITE
        white_mobility = sum(1 for _ in board.pseudo_legal_moves())
        board.turn = BLACK
        black_mobility = sum(1 for _ in board.pseudo_legal_moves())
    finally:
        board.turn = original_turn
    return 2 * (white_mobility - black_mobility)


def relative_evaluation(board: ChessBoard) -> int:
    value = evaluate_board(board)
    return value if board.turn == WHITE else -value


def winning_side_from_score(score: int) -> str | None:
    if score > 0:
        return WHITE
    if score < 0:
        return BLACK
    return None
