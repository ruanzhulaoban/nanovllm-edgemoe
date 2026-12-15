"""Shared nested codebook, one BF16 scale per contiguous group."""
import os
from dataclasses import dataclass
import numpy as np
import torch
from ex0_prefix_tree import encode_tree
from ex0_quality import main


@dataclass(frozen=True)
class Group:
    mode: str
    size: int

    def normalize(self, x):
        if x.shape[-1] % self.size:
            raise ValueError("a scale group may not cross a matrix row")
        rows = x.reshape(-1, self.size)
        if self.mode == "rms":
            s = np.sqrt(np.mean(rows**2, axis=1, keepdims=True))
        elif self.mode == "absmax":
            s = np.max(np.abs(rows), axis=1, keepdims=True)
        else:
            raise ValueError(self.mode)
        scale = torch.from_numpy(s).bfloat16()
        # Keep a zero reconstruction multiplier for all-zero groups.
        divisor = scale.float().numpy()
        return (rows / np.where(divisor == 0, 1, divisor)).reshape(x.shape), scale

    def config(self, c):
        extra = 2048 * 768 // self.size * 2
        layout = [size + extra for size in c["projection_layout_bytes"]]
        diff = sum(layout) - c["target_bytes"]
        return dict(c, normalization=self.mode, group_size=self.size, scale_bytes=3*extra,
                    projection_layout_bytes=layout, layout_bytes=sum(layout),
                    deviation_bytes=diff, deviation_pct=100*diff/c["target_bytes"])


if __name__ == "__main__":
    name = os.environ["GROUP_CASE"]
    mode, size = name.split("_")
    main(encoder=encode_tree, initializer="nested4", experiment=name,
         grouping=Group(mode, int(size)))
