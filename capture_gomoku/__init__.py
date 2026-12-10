"""CaptureGomoku: variable-board, asymmetric-reserve capture five-in-a-row AI."""

from .game_py import (
    BLACK,
    WHITE,
    EMPTY,
    PHASE_PLACE,
    PHASE_CHOOSE_LINE,
    PHASE_REMOVE,
    NUM_SPATIAL_CHANNELS,
    NUM_GLOBAL_FEATURES,
    NUM_LINE_ACTIONS,
    AXES,
    LINE_D4_PERM,
    CaptureGomokuState,
    HeuristicPlayer,
    d4_transform_coord,
    d4_transform_array,
    d4_transform_policy,
)

__all__ = [
    "BLACK",
    "WHITE",
    "EMPTY",
    "PHASE_PLACE",
    "PHASE_CHOOSE_LINE",
    "PHASE_REMOVE",
    "NUM_SPATIAL_CHANNELS",
    "NUM_GLOBAL_FEATURES",
    "NUM_LINE_ACTIONS",
    "AXES",
    "LINE_D4_PERM",
    "CaptureGomokuState",
    "HeuristicPlayer",
    "d4_transform_coord",
    "d4_transform_array",
    "d4_transform_policy",
]
