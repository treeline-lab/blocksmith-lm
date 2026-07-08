import math

def get_lr_cosine_schedule(t: int, alpha_max: float, alpha_min: float, T_w: int, T_c: int) -> float:
    """Warmup linear to alpha_max, cosine decay to alpha_min, then hold."""

    # (Warm-up) If 𝑡 < 𝑇𝑤, then 𝛼𝑡 =𝑡/𝑇𝑤 * 𝛼max.
    # (Cosine annealing) If 𝑇𝑤 ≤ 𝑡 ≤ 𝑇𝑐, then 𝛼𝑡 = 𝛼min + 1/2 (1 + cos(𝑡−𝑇𝑤)/(𝑇𝑐−𝑇𝑤) * 𝜋)) * (𝛼max− 𝛼min).
    # (Post-annealing) If 𝑡 > 𝑇𝑐, then 𝛼𝑡 = 𝛼min.
    # t: iteration number
    # alpha_max: maximum learning rate
    # alpha_min: minimum learning rate
    # T_w: warm-up period
    # T_c: cosine annealing period

    if t < T_w:
        return t / T_w * alpha_max
    elif t <= T_c:
        return alpha_min + 1/2 * (1 + math.cos((t - T_w) / (T_c - T_w) * math.pi)) * (alpha_max - alpha_min)
    else:
        return alpha_min