"""BC4/BC5 block (de)compression for terrain grit maps (GritMap2 = 1024^2 BC5, 16-byte blocks)."""
import numpy as np


def bc4_decode(blocks):
    """blocks: (..., 8) uint8 -> (..., 4, 4) uint8."""
    e0 = blocks[..., 0].astype(np.int32); e1 = blocks[..., 1].astype(np.int32)
    bits = np.zeros(blocks.shape[:-1], np.uint64)
    for k in range(6):
        bits |= blocks[..., 2+k].astype(np.uint64) << np.uint64(8*k)
    idx = np.stack([(bits >> np.uint64(3*i)) & np.uint64(7) for i in range(16)], -1).astype(np.int32)
    pal = np.zeros(blocks.shape[:-1]+(8,), np.int32)
    pal[..., 0] = e0; pal[..., 1] = e1
    big = e0 > e1
    for i in range(1, 7):
        pal[..., 1+i] = np.where(big, ((7-i)*e0+i*e1)//7, 0)
    for i in range(1, 5):
        pal[..., 1+i] = np.where(big, pal[..., 1+i], ((5-i)*e0+i*e1)//5)
    pal[..., 6] = np.where(big, pal[..., 6], 0)
    pal[..., 7] = np.where(big, pal[..., 7], 255)
    out = np.take_along_axis(pal, idx, -1)
    return out.reshape(blocks.shape[:-1]+(4, 4)).astype(np.uint8)


def bc4_encode(tex):
    """tex: (H, W) uint8, H, W multiples of 4 -> (H/4, W/4, 8) uint8 (8-value mode, exact for flat blocks)."""
    H, W = tex.shape
    b = tex.reshape(H//4, 4, W//4, 4).transpose(0, 2, 1, 3).reshape(H//4, W//4, 16).astype(np.int32)
    hi = b.max(-1); lo = b.min(-1)
    out = np.zeros((H//4, W//4, 8), np.uint8)
    flat = hi == lo
    e0 = np.where(flat, hi, hi); e1 = np.where(flat, np.maximum(lo-1, 0), lo)
    e1 = np.where(flat & (hi == 0), 0, e1)
    e0 = np.where(flat & (hi == 0), 1, e0)          # (1,0): palette 1,0,... index 1 -> 0
    out[..., 0] = e0; out[..., 1] = e1
    pal = np.zeros((H//4, W//4, 8), np.int32)
    pal[..., 0] = e0; pal[..., 1] = e1
    for i in range(1, 7):
        pal[..., 1+i] = ((7-i)*e0+i*e1)//7
    err = np.abs(b[..., :, None]-pal[..., None, :])
    idx = err.argmin(-1).astype(np.uint64)
    bits = np.zeros((H//4, W//4), np.uint64)
    for i in range(16):
        bits |= idx[..., i] << np.uint64(3*i)
    for k in range(6):
        out[..., 2+k] = ((bits >> np.uint64(8*k)) & np.uint64(255)).astype(np.uint8)
    return out


def grit_decode(raw, side=1024):
    """GritMap2 bytes -> (side, side, 2) uint8 (BC5: R, G)."""
    nb = side//4
    blk = np.frombuffer(raw, np.uint8).reshape(nb, nb, 16)
    out = np.zeros((side, side, 2), np.uint8)
    for c in range(2):
        d = bc4_decode(blk[..., 8*c:8*c+8])          # (nb, nb, 4, 4)
        out[..., c] = d.transpose(0, 2, 1, 3).reshape(side, side)
    return out


def grit_encode(tex):
    nb = tex.shape[0]//4
    out = np.zeros((nb, nb, 16), np.uint8)
    for c in range(2):
        out[..., 8*c:8*c+8] = bc4_encode(tex[..., c])
    return out.tobytes()
