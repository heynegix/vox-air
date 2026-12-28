"""Keep the weights of a network as 8-bit integers and expand them only while they are used."""
import torch


class Int8Weight(torch.nn.Module):
    """A linear or convolution layer whose weight is int8 with one scale per output row, rebuilt in the
    input's precision for each use."""

    def __init__(self, src):
        super().__init__()
        self.src = src
        w = src.weight.data.float()
        flat = w.abs().flatten(1).amax(1).view(-1, *[1] * (w.dim() - 1))
        if isinstance(src, torch.nn.ConvTranspose2d):  # output channels are the second axis
            flat = w.abs().amax((0, 2, 3), keepdim=True)
        s = flat.clamp(min=1e-8) / 127
        self.register_buffer("q", torch.round(w / s).clamp(-127, 127).to(torch.int8))
        self.register_buffer("s", s.to(src.weight.dtype))
        del src.weight
        src.weight = None

    def forward(self, x):
        w = self.q.to(x.dtype) * self.s.to(x.dtype)
        c = self.src
        F = torch.nn.functional
        if isinstance(c, torch.nn.Linear):
            return F.linear(x, w, c.bias)
        if isinstance(c, torch.nn.ConvTranspose2d):
            return F.conv_transpose2d(x, w, c.bias, c.stride, c.padding, c.output_padding, c.groups, c.dilation)
        return F.conv2d(x, w, c.bias, c.stride, c.padding, c.dilation, c.groups)


def shrink(module, smallest=60_000):
    for name, child in list(module.named_children()):
        if isinstance(child, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            if child.weight.numel() >= smallest:
                setattr(module, name, Int8Weight(child))
        else:
            shrink(child, smallest)
