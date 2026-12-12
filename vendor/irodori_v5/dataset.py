import torch


def pad_latents(values):
    # A masked dummy token keeps all-empty prefixes valid for SDPA and DDP.
    length = max(1, max(len(x) for x in values))
    result = values[0].new_zeros(len(values), length, values[0].shape[-1])
    mask = torch.zeros(len(values), length, dtype=torch.bool)
    for i, value in enumerate(values):
        result[i, : len(value)] = value
        mask[i, : len(value)] = True
    return result, mask
