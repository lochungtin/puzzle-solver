from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Distances are in photo pixels, for pieces about 290 px across."""

    # outline
    threshold: float = 45.0
    outline_points: int = 1200
    outline_smooth: float = 1.5

    # corners
    corner_reach: int = 14  # points looked at either side when measuring a turn
    corner_min_turn: float = 45.0  # degrees

    # edges
    flat_limit: float = 22.0
    curve_points: int = 128

    # matching
    length_limit: float = 10.0  # candidates may differ this much, corner to corner
    length_refuse: float = 20.0  # a joint differing more than this is never allowed
    icp_rounds: int = 4
    icp_window: int = 20
    dtw_band: int = 3  # wider bands gain nothing: true partners barely need warping
    keep: int = 32  # candidates kept per edge in the match graph, 256 at most
    full_search_limit: int = 250_000  # above this many pairs, filter with DTW first

    # assembly
    use_squares: bool = True  # trust joints that close a 2x2 square before others
    min_confidence: float = 1.1  # a joint backed by one edge only needs at least this
    poor_factor: float = 3.0  # a joint this many times the typical cost is refused
    small_leftover: int = 40  # with this few pieces left, try them all in every gap
    repair_tries: int = 24  # joints of one attempt to doubt, one at a time
    repair_width: int = 8  # attempts to go on from in each round
    repair_patience: int = 2  # give up after this many rounds without progress
    # partial grids kept by the beam search; the next number is tried if one falls short
    gpu_beam_widths: tuple = (4_000, 64_000)
    cpu_beam_widths: tuple = (1_000, 8_000)
