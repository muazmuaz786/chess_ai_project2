from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pygame

from engine import BLACK, WHITE, ChessBoard, Move, color_of, move_to_san, opponent, square_name


BOARD_SIZE = 640
SQUARE_SIZE = BOARD_SIZE // 8
PANEL_WIDTH = 300
WINDOW_SIZE = (BOARD_SIZE + PANEL_WIDTH, BOARD_SIZE)

LIGHT = (238, 214, 175)
DARK = (176, 132, 84)
SELECTED = (245, 203, 92)
LEGAL_DOT = (78, 150, 96)
CAPTURE_RING = (180, 72, 67)
PANEL_BG = (31, 34, 38)
PANEL_TEXT = (235, 238, 241)
MUTED_TEXT = (167, 174, 184)
WHITE_PIECE = (246, 243, 234)
BLACK_PIECE = (34, 37, 42)


@dataclass
class PromotionChoice:
    move: Move
    rect: pygame.Rect


class ChessGUI:
    def __init__(self, ai=None, human_color: Optional[str] = WHITE):
        pygame.init()
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption("Scratch TensorFlow Chess AI")
        self.clock = pygame.time.Clock()
        self.board = ChessBoard()
        self.ai = ai
        self.human_color = human_color
        self.ai_color = opponent(human_color) if ai is not None and human_color else None
        self.selected: Optional[tuple[int, int]] = None
        self.selected_moves: list[Move] = []
        self.pending_promotions: list[PromotionChoice] = []
        self.history: list[str] = []
        self.last_move: Optional[Move] = None
        self.thinking = False
        self.status = self.board.game_status()

        self.piece_font = pygame.font.SysFont("arial", 42, bold=True)
        self.title_font = pygame.font.SysFont("arial", 24, bold=True)
        self.text_font = pygame.font.SysFont("arial", 18)
        self.small_font = pygame.font.SysFont("arial", 14)
        self.reset_rect = pygame.Rect(BOARD_SIZE + 24, WINDOW_SIZE[1] - 58, 110, 34)

    def run(self) -> None:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self.reset()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)

            if self._ai_should_move():
                self.make_ai_move()

            self.draw()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()

    def reset(self) -> None:
        self.board = ChessBoard()
        self.selected = None
        self.selected_moves = []
        self.pending_promotions = []
        self.history = []
        self.last_move = None
        self.status = self.board.game_status()

    def handle_click(self, pos: tuple[int, int]) -> None:
        if self.reset_rect.collidepoint(pos):
            self.reset()
            return
        if self.status.is_over or self._ai_should_move():
            return
        if self.pending_promotions:
            self.handle_promotion_click(pos)
            return
        if not (0 <= pos[0] < BOARD_SIZE and 0 <= pos[1] < BOARD_SIZE):
            return

        row, col = pos[1] // SQUARE_SIZE, pos[0] // SQUARE_SIZE
        if self.selected:
            matching = [
                move
                for move in self.selected_moves
                if move.to_row == row and move.to_col == col
            ]
            if len(matching) == 1:
                self.make_move(matching[0])
                return
            if len(matching) > 1:
                self.open_promotion_picker(matching)
                return

        piece = self.board.board[row][col]
        if piece != "." and color_of(piece) == self.board.turn:
            self.select_square(row, col)
        else:
            self.selected = None
            self.selected_moves = []

    def handle_promotion_click(self, pos: tuple[int, int]) -> None:
        for choice in self.pending_promotions:
            if choice.rect.collidepoint(pos):
                self.make_move(choice.move)
                self.pending_promotions = []
                return
        self.pending_promotions = []

    def select_square(self, row: int, col: int) -> None:
        if self.human_color is not None and self.board.turn != self.human_color:
            return
        self.selected = (row, col)
        self.selected_moves = [
            move
            for move in self.board.legal_moves()
            if move.from_row == row and move.from_col == col
        ]

    def open_promotion_picker(self, moves: list[Move]) -> None:
        start_x = BOARD_SIZE // 2 - 2 * 54
        start_y = BOARD_SIZE // 2 - 32
        self.pending_promotions = []
        for index, move in enumerate(moves):
            rect = pygame.Rect(start_x + index * 54, start_y, 48, 64)
            self.pending_promotions.append(PromotionChoice(move=move, rect=rect))

    def make_move(self, move: Move) -> None:
        san = move_to_san(self.board, move)
        self._record_history(san)
        self.board.make_move(move)
        self.status = self.board.game_status()
        self.last_move = move
        self.selected = None
        self.selected_moves = []

    def make_ai_move(self) -> None:
        if self.ai is None:
            return
        self.thinking = True
        self.draw()
        pygame.display.flip()
        pygame.event.pump()
        result = self.ai.choose_move(self.board)
        self.thinking = False
        if result.move is not None:
            self.make_move(result.move)

    def _record_history(self, san: str) -> None:
        move_number = self.board.fullmove_number
        if self.board.turn == WHITE:
            self.history.append(f"{move_number}. {san}")
        elif self.history:
            self.history[-1] = f"{self.history[-1]} {san}"
        else:
            self.history.append(f"{move_number}... {san}")

    def _ai_should_move(self) -> bool:
        return (
            self.ai is not None
            and self.ai_color == self.board.turn
            and not self.status.is_over
            and not self.thinking
        )

    def draw(self) -> None:
        self.draw_board()
        self.draw_panel()
        if self.pending_promotions:
            self.draw_promotion_picker()

    def draw_board(self) -> None:
        for row in range(8):
            for col in range(8):
                rect = pygame.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE)
                color = LIGHT if (row + col) % 2 == 0 else DARK
                pygame.draw.rect(self.screen, color, rect)

                if self.last_move and (row, col) in {
                    (self.last_move.from_row, self.last_move.from_col),
                    (self.last_move.to_row, self.last_move.to_col),
                }:
                    pygame.draw.rect(self.screen, (207, 190, 91), rect, width=5)

                if self.selected == (row, col):
                    pygame.draw.rect(self.screen, SELECTED, rect, width=5)

        for move in self.selected_moves:
            center = (
                move.to_col * SQUARE_SIZE + SQUARE_SIZE // 2,
                move.to_row * SQUARE_SIZE + SQUARE_SIZE // 2,
            )
            target = self.board.board[move.to_row][move.to_col]
            if target != "." or move.is_en_passant:
                pygame.draw.circle(self.screen, CAPTURE_RING, center, 28, width=5)
            else:
                pygame.draw.circle(self.screen, LEGAL_DOT, center, 10)

        for row in range(8):
            for col in range(8):
                piece = self.board.board[row][col]
                if piece != ".":
                    self.draw_piece(row, col, piece)

        self.draw_coordinates()

    def draw_piece(self, row: int, col: int, piece: str) -> None:
        center = (
            col * SQUARE_SIZE + SQUARE_SIZE // 2,
            row * SQUARE_SIZE + SQUARE_SIZE // 2,
        )
        fill = WHITE_PIECE if piece.isupper() else BLACK_PIECE
        outline = BLACK_PIECE if piece.isupper() else WHITE_PIECE
        pygame.draw.circle(self.screen, fill, center, 28)
        pygame.draw.circle(self.screen, outline, center, 28, width=2)
        label = piece.upper()
        text_color = BLACK_PIECE if piece.isupper() else WHITE_PIECE
        text = self.piece_font.render(label, True, text_color)
        self.screen.blit(text, text.get_rect(center=center))

    def draw_coordinates(self) -> None:
        for col, file_name in enumerate("abcdefgh"):
            text = self.small_font.render(file_name, True, (54, 47, 42))
            self.screen.blit(text, (col * SQUARE_SIZE + 5, BOARD_SIZE - 18))
        for row in range(8):
            rank = str(8 - row)
            text = self.small_font.render(rank, True, (54, 47, 42))
            self.screen.blit(text, (4, row * SQUARE_SIZE + 4))

    def draw_panel(self) -> None:
        panel = pygame.Rect(BOARD_SIZE, 0, PANEL_WIDTH, BOARD_SIZE)
        pygame.draw.rect(self.screen, PANEL_BG, panel)
        x = BOARD_SIZE + 24
        y = 24

        self._blit("Scratch Chess AI", self.title_font, PANEL_TEXT, x, y)
        y += 44
        turn = "White" if self.board.turn == WHITE else "Black"
        self._blit(f"Turn: {turn}", self.text_font, PANEL_TEXT, x, y)
        y += 28
        self._blit(self.status_text(), self.text_font, self._status_color(), x, y)
        y += 32
        if self.thinking:
            self._blit("AI thinking...", self.text_font, (241, 196, 96), x, y)
            y += 30
        elif self.ai_color:
            side = "White" if self.ai_color == WHITE else "Black"
            self._blit(f"AI: {side}", self.text_font, MUTED_TEXT, x, y)
            y += 30

        fen_lines = self._wrap(self.board.to_fen(), 30)
        self._blit("FEN", self.small_font, MUTED_TEXT, x, y)
        y += 18
        for line in fen_lines[:3]:
            self._blit(line, self.small_font, MUTED_TEXT, x, y)
            y += 17

        y += 16
        self._blit("Moves", self.title_font, PANEL_TEXT, x, y)
        y += 32
        for line in self.history[-16:]:
            self._blit(line, self.text_font, PANEL_TEXT, x, y)
            y += 24

        pygame.draw.rect(self.screen, (64, 70, 78), self.reset_rect, border_radius=5)
        reset_text = self.text_font.render("Reset", True, PANEL_TEXT)
        self.screen.blit(reset_text, reset_text.get_rect(center=self.reset_rect.center))

    def draw_promotion_picker(self) -> None:
        overlay = pygame.Surface((BOARD_SIZE, BOARD_SIZE), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 110))
        self.screen.blit(overlay, (0, 0))
        for choice in self.pending_promotions:
            pygame.draw.rect(self.screen, (242, 239, 229), choice.rect, border_radius=6)
            pygame.draw.rect(self.screen, (32, 35, 40), choice.rect, width=2, border_radius=6)
            piece = choice.move.promotion or "Q"
            text = self.piece_font.render(piece.upper(), True, BLACK_PIECE)
            self.screen.blit(text, text.get_rect(center=choice.rect.center))

    def status_text(self) -> str:
        if self.status.state == "ongoing":
            return "Game in progress"
        if self.status.state == "check":
            return "Check"
        if self.status.state == "checkmate":
            winner = "White" if self.status.winner == WHITE else "Black"
            return f"Checkmate: {winner} wins"
        if self.status.state == "stalemate":
            return "Draw: stalemate"
        if self.status.state == "fifty_move":
            return "Draw: fifty-move rule"
        if self.status.state == "insufficient_material":
            return "Draw: insufficient material"
        if self.status.state == "threefold_repetition":
            return "Draw: threefold repetition"
        return self.status.state

    def _status_color(self) -> tuple[int, int, int]:
        if self.status.state in {"check", "checkmate"}:
            return (239, 118, 98)
        if self.status.is_over:
            return (125, 211, 173)
        return PANEL_TEXT

    def _blit(self, text: str, font: pygame.font.Font, color: tuple[int, int, int], x: int, y: int) -> None:
        rendered = font.render(text, True, color)
        self.screen.blit(rendered, (x, y))

    def _wrap(self, text: str, width: int) -> list[str]:
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if len(candidate) <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines
