import math

def get_lr_cosine_schedule(t: int, alpha_max: float, alpha_min: float, T_w: int, T_c: int) -> float:
    """Warmup linear to alpha_max, cosine decay to alpha_min, then hold."""

    # Three phases over iteration t: linear ramp from 0 to alpha_max during the
    # first T_w steps, a half-cosine from alpha_max down to alpha_min between
    # T_w and T_c, and alpha_min from then on.
    if t < T_w:
        return t / T_w * alpha_max
    elif t <= T_c:
        # A zero-length annealing phase (T_c == T_w) pins this instant to the
        # end of warmup rather than dividing by zero.
        progress = 0.0 if T_c == T_w else (t - T_w) / (T_c - T_w)
        return alpha_min + 1/2 * (1 + math.cos(progress * math.pi)) * (alpha_max - alpha_min)
    else:
        return alpha_min