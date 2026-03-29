import torch


def forward(group_inds, out_inds):
    """Fill ``out_inds`` with 0-based indices within each group.

    The output at position ``i`` equals the number of previous elements that
    share ``group_inds[i]`` in the original order. This mirrors the behavior
    SST expects from the TorchEx extension.
    """
    if group_inds.numel() == 0:
        return

    if group_inds.dim() != 1 or out_inds.dim() != 1:
        raise ValueError('group_inds and out_inds must be 1D tensors')
    if group_inds.shape != out_inds.shape:
        raise ValueError('group_inds and out_inds must have the same shape')

    device = group_inds.device
    n = group_inds.numel()

    group_inds_i64 = group_inds.to(torch.int64)
    order = torch.argsort(group_inds_i64 * (n + 1) + torch.arange(
        n, device=device, dtype=torch.int64))
    sorted_group_inds = group_inds_i64[order]

    start_mask = torch.ones(n, device=device, dtype=torch.bool)
    start_mask[1:] = sorted_group_inds[1:] != sorted_group_inds[:-1]
    start_pos = torch.nonzero(start_mask, as_tuple=False).flatten()

    lengths = torch.empty_like(start_pos)
    lengths[:-1] = start_pos[1:] - start_pos[:-1]
    lengths[-1] = n - start_pos[-1]
    repeated_start_pos = torch.repeat_interleave(start_pos, lengths)

    inner_inds = torch.arange(n, device=device, dtype=torch.int64)
    inner_inds = inner_inds - repeated_start_pos

    out_inds.fill_(-1)
    out_inds[order] = inner_inds.to(out_inds.dtype)
