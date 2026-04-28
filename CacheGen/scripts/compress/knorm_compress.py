import token

import torch

def knorm_press(kv_tensor, rate=0.3):
    """
    Apply KNormPress to the input KV tensor.
    
    Args:
        kv_tensor (torch.Tensor): The input KV tensor of shape (batch_size, 2, num_heads, seq_len, head_dim).
    
    Returns:
        torch.Tensor: The compressed KV tensor.
    """
    
    k_cache = kv_tensor[:, 0, :, :, :]
    
    score = torch.norm(k_cache, dim=-1)
    final_scores = score.amax(dim=(0, 1))  # 取所有layer和head的最大值
    final_scores = final_scores.to(torch.float32)
    threshold = torch.quantile(final_scores, rate)
    mask = final_scores >= threshold
    mask = mask.view(1, 1, 1, -1, 1)  # 调整mask的形状以便广播
    compressed_kv = kv_tensor[mask.expand(28, 2, 8, -1, 128)].view(28, 2, 8, -1, 128)  # 根据mask压缩KV
    new_seq_len = mask.sum().item()
    compressed_kv = compressed_kv.reshape(28, 2, 8, new_seq_len, 128)  # 调整形状以适应剩余的seq_len

    return compressed_kv, mask