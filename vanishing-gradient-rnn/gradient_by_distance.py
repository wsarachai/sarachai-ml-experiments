"""How much of the gradient at the last step reaches a step that is k steps earlier?"""
import torch


def scaled_orthogonal(size, gain):
    """A matrix whose singular values all equal gain, so it stretches every vector by the same factor."""
    return gain * torch.linalg.qr(torch.randn(size, size))[0]


def gradient_norms(gain, steps=50, size=64, activation=torch.tanh):
    """Norm of d(loss) / d(h) for every state, divided by its value at the last step."""
    W = scaled_orthogonal(size, gain)
    h = torch.zeros(size, requires_grad=True)
    states = [h]
    for _ in range(steps):
        h = activation(W @ h + 0.5 * torch.randn(size))   # random input at every step
        h.retain_grad()
        states.append(h)
    (h @ torch.randn(size)).backward()                    # any loss that depends on the last state
    norms = torch.stack([s.grad.norm() for s in states])
    return (norms / norms[-1]).flip(0)                    # position k: k steps before the end


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    print("steps back        10        25        50")
    for name, activation in (("linear", lambda x: x), ("tanh", torch.tanh)):
        for gain in (0.9, 1.0, 1.1, 1.5):
            r = gradient_norms(gain, activation=activation)
            print(f"{name:6} gain {gain}" + "".join(f"{r[k]:10.2g}" for k in (10, 25, 50)))
