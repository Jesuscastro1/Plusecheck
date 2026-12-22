"""Size-matched comparators independent of the original spatial encoder."""

from dense21 import DenseAE
from screen import REG, SpatialAE
from torch import nn

PARENTS = {"P3": "V3.1", "P4": "V3.2", "P5": "C5", "P6": "C6"}


class Reduce(nn.Module):
    def forward(self, x):
        return x.reshape(x.size(0), x.size(1), 2, 8, 4).mean((3, 4))


class Expand(nn.Module):
    def forward(self, x):
        return x[:, :, :, None, None].expand(-1, -1, -1, 8, 4).reshape(x.size(0), x.size(1), 16, 4)


def matched(key):
    if key == "Slim":
        return DenseAE(64, 5, 8, "batch", hidden=64), 5, 1
    net = SpatialAE(**REG[PARENTS[key]][2])
    net.encoder = nn.Sequential(net.encoder, Reduce())
    net.decoder = nn.Sequential(Expand(), net.decoder)
    return net, 32, 16
