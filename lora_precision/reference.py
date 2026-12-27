"""Small PyTorch reference for the scoring rule and a fresh CPU experiment.

The real probe consumes projections from a backend. The CPU example below uses
symmetric row quantization in a common basis and omits model-specific rotations.
"""

import torch

from .policy import choose


def gram(b: torch.Tensor) -> torch.Tensor:
    """B is [out, rank] with gains and output gates already applied.

    Concatenate adapters along rank *before* this operation. Otherwise the
    cross terms between adapters targeting the same output would disappear.
    """
    if b.ndim != 2 or min(b.shape) == 0 or not b.is_floating_point():
        raise ValueError("expected a non-empty floating [out, rank] tensor")
    b = b.float()
    return b.T @ b


def energy(h16: torch.Tensor, h8: torch.Tensor, bt_b: torch.Tensor) -> torch.Tensor:
    """Squared output perturbation before the final BF16 add, on sampled rows.

    Both low-rank projections are floating outputs. h8 is already dequantized.
    Returns a device scalar so the caller can collect scores in a single transfer.
    """
    if h16.ndim != 2 or h16.shape != h8.shape or min(h16.shape) == 0:
        raise ValueError("projections must share [sampled tokens, rank]")
    if not (h16.is_floating_point() and h8.is_floating_point() and bt_b.is_floating_point()):
        raise ValueError("dequantize projections before scoring")
    if bt_b.shape != (h16.shape[1], h16.shape[1]):
        raise ValueError("Gram matrix does not match the packed rank")
    diff = h8.float() - h16.float()
    return ((diff @ bt_b.float()) * diff).sum().clamp_min(0)


def quantize_rows(x):
    """Reference symmetric INT8 codes and one FP32 scale per row."""
    if x.ndim != 2 or not x.is_floating_point() or min(x.shape) == 0:
        raise ValueError("expected a floating matrix")
    x = x.float()
    peak = x.abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127, 1.0)
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale


def project_cpu(x, a):
    """CPU W8A8 reference with integer accumulation. No timing claims."""
    if x.device.type != "cpu" or a.device.type != "cpu":
        raise ValueError("the reference integer product runs on CPU")
    qx, sx = quantize_rows(x)
    qa, sa = quantize_rows(a)
    if x.shape[1] != a.shape[1] or x.shape[1] * 127**2 > torch.iinfo(torch.int32).max:
        raise ValueError("incompatible or oversized dot product")
    acc = qx.int() @ qa.int().T
    return (acc.float() * sx * sa.T).bfloat16()


@torch.no_grad()
def demo(seed=37):
    """Run synthetic probes and a switched second pass with four adapters."""
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(*shape):
        return torch.randn(shape, generator=generator, device="cpu").bfloat16()

    families = ("input", "output")
    scores, factors = {}, {}
    for block in range(1, 9):
        for family in families:
            x = sample(32, 64)
            # Each tiny adapter has its own rank and strength.
            ranks = (4, 8, 4, 2)
            a = torch.cat([sample(r, 64) for r in ranks])
            b = torch.cat(
                [sample(48, r) * gain for r, gain in zip(ranks, (0.70, 0.48, 0.28, 0.18))], dim=1
            )
            h16 = (x.float() @ a.float().T).bfloat16()
            h8 = project_cpu(x, a)
            score = energy(h16, h8, gram(b))
            direct = ((h8.float() - h16.float()) @ b.float().T).square().sum()
            torch.testing.assert_close(score, direct, atol=1e-5, rtol=2e-5)
            scores[block, family] = score.item()
            factors[block, family] = a, b

    selected = choose(scores, 4, blocks=8, sites=families)
    squared_error = total = 0.0
    for group, (a, b) in factors.items():
        x = sample(32, 64)
        h = (x.float() @ a.float().T).bfloat16()
        candidate = project_cpu(x, a) if group in selected else h
        ref = (h.float() @ b.float().T).bfloat16().float()
        mixed = (candidate.float() @ b.float().T).bfloat16().float()
        squared_error += (ref - mixed).square().sum().item()
        total += ref.square().sum().item()
    return selected, (squared_error / total) ** 0.5


if __name__ == "__main__":
    mask, error = demo()
    print("Synthetic CPU experiment | four adapters | checked 16 Gram identities")
    print("Chosen INT8 groups:", sorted(mask))
    print(f"Fresh-input relative update difference: {100 * error:.3f}%")
