from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

from engine import BLACK, WHITE, ChessBoard


PIECE_CHANNELS = {
    "P": 0,
    "N": 1,
    "B": 2,
    "R": 3,
    "Q": 4,
    "K": 5,
    "p": 6,
    "n": 7,
    "b": 8,
    "r": 9,
    "q": 10,
    "k": 11,
}
INPUT_SHAPE = (8, 8, 18)


def encode_board(board: ChessBoard) -> np.ndarray:
    """Encode a position as an 8x8x18 tensor from White's perspective."""
    encoded = np.zeros(INPUT_SHAPE, dtype=np.float32)
    for row in range(8):
        for col in range(8):
            piece = board.board[row][col]
            if piece != ".":
                encoded[row, col, PIECE_CHANNELS[piece]] = 1.0

    encoded[:, :, 12] = 1.0 if board.turn == WHITE else 0.0
    encoded[:, :, 13] = 1.0 if "K" in board.castling_rights else 0.0
    encoded[:, :, 14] = 1.0 if "Q" in board.castling_rights else 0.0
    encoded[:, :, 15] = 1.0 if "k" in board.castling_rights else 0.0
    encoded[:, :, 16] = 1.0 if "q" in board.castling_rights else 0.0
    if board.en_passant is not None:
        row, col = board.en_passant
        encoded[row, col, 17] = 1.0
    return encoded


def residual_block(x: tf.Tensor, filters: int) -> tf.Tensor:
    shortcut = x
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Add()([shortcut, x])
    return tf.keras.layers.Activation("relu")(x)


def build_value_model(input_shape: tuple[int, int, int] = INPUT_SHAPE) -> tf.keras.Model:
    """Small residual value network. Output is in [-1, 1], White perspective."""
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    for _ in range(4):
        x = residual_block(x, 64)
    x = tf.keras.layers.Conv2D(16, 1, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    outputs = tf.keras.layers.Dense(1, activation="tanh")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="scratch_chess_value_net")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def load_or_create_model(model_path: Optional[str | Path]) -> tf.keras.Model:
    if model_path:
        path = Path(model_path)
        if path.exists():
            return tf.keras.models.load_model(path)
    return build_value_model()


def save_model(model: tf.keras.Model, model_path: str | Path) -> None:
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def terminal_value(board: ChessBoard) -> Optional[float]:
    status = board.game_status()
    if status.state == "checkmate":
        return 1.0 if status.winner == WHITE else -1.0
    if status.is_over:
        return 0.0
    return None


def material_value(board: ChessBoard) -> float:
    return float(np.tanh(board.material_score() / 1800.0))


def evaluate_position(
    board: ChessBoard,
    model: Optional[tf.keras.Model] = None,
    blend_material: bool = True,
) -> float:
    """Return a White-perspective value for the current position."""
    terminal = terminal_value(board)
    if terminal is not None:
        return terminal

    material = material_value(board)
    if model is None:
        return material

    tensor = encode_board(board)[np.newaxis, ...]
    neural_value = float(model(tensor, training=False).numpy()[0, 0])
    if blend_material:
        return 0.75 * neural_value + 0.25 * material
    return neural_value


def train_value_model(
    model: tf.keras.Model,
    positions: np.ndarray,
    labels: np.ndarray,
    epochs: int,
    batch_size: int,
    validation_split: float = 0.1,
) -> tf.keras.callbacks.History:
    labels = labels.astype(np.float32).reshape(-1, 1)
    return model.fit(
        positions.astype(np.float32),
        labels,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split if len(positions) >= 10 else 0.0,
        shuffle=True,
    )
