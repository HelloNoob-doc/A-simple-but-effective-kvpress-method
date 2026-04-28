import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def replace_top_with_mean_1d(tensor, rate=0.1):
    # 获取输入张量的设备信息
    device = tensor.device
    
    n = tensor.shape[0]
    half_rate = rate / 2
    k = int(n * half_rate)
    
    # 获取要移除的索引
    topk_values, topk_indices = torch.topk(tensor, k)
    leastk_values, leastk_indices = torch.topk(tensor, k, largest=False)
    remove_indices = torch.cat([topk_indices, leastk_indices])
    
    # 创建索引张量并确保它在同一设备上
    indices = torch.arange(n, device=device)
    
    # 使用isin函数（现在所有张量都在同一设备上）
    mask = ~torch.isin(indices, remove_indices)
    mean_value = tensor[mask].mean()
    
    # 替换操作
    tensor[remove_indices] = mean_value
    
    return tensor

def replace_top_with_mean(tensor, rate=0.1):
    
    n = tensor.shape[0]
    
    for i in range(n):
        tensor[i] = replace_top_with_mean_1d(tensor[i], rate)

    return tensor

def local_fp16_to_int8(float16_tensor, axis=1):
    tensor = float16_tensor.to(device)

    # 将channel维以外的维度铺展开
    channels_data = tensor.flatten(0, 2)
    channels_data = channels_data.transpose(0, 1)
    
    # 使用分位数的方法获取剔除极值后的通道数据
    channels_data = replace_top_with_mean(channels_data, rate=0.1)

    # 计算每个通道的最小值和最大值（忽略极值）
    tensor_min = channels_data.min(dim=1)[0]
    tensor_max = channels_data.max(dim=1)[0]
    
    # 拓展最值张量，使其可以进行广播操作
    tensor_min = tensor_min.view(1, 1, 1, -1)
    tensor_max = tensor_max.view(1, 1, 1, -1)

    scales = (tensor_max - tensor_min) / 255.0
    zero_points = 0
    
    # 量化
    int8_tensor = torch.clamp(torch.round(float16_tensor / scales) + zero_points, -128, 127).to(torch.int8)
    
    return int8_tensor, scales