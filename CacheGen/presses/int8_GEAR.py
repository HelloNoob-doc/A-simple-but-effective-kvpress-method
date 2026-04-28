import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def replace_top_with_mean_1d(tensor, rate=0.1):
    n = tensor.shape[0]
    half_rate = rate / 2
    k = int(n * half_rate)
    topk_values, topk_indices = torch.topk(tensor, k, largest=True)
    leastk_values, leastk_indices = torch.topk(tensor, k, largest=False)
    remove_indices = torch.cat([topk_indices, leastk_indices])
    mean_value = tensor[~torch.isin(torch.arange(n).to(device), remove_indices)].mean()
    tensor[remove_indices] = mean_value
    return tensor

def replace_top_with_mean(tensor, rate=0.1):
    
    n = tensor.shape[0]
    
    for i in range(n):
        tensor[i] = replace_top_with_mean_1d(tensor[i], rate)

    return tensor

def rate_detect(tensor, rate=0.1):
    n = tensor.shape[1]
    half_rate = rate / 2

    #将负值与正值的极值均考虑进来
    k = int(n * half_rate)

    topk_values, topk_indices = torch.topk(tensor, k, dim=1, largest=True)
    leastk_values, leastk_indices = torch.topk(tensor, k, dim=1, largest=False)
    outlier = torch.cat([topk_indices, leastk_indices], dim=1)

    return outlier

# def batch_scatter(indices, src, batch_size=10000):
#     """
#     分批执行scatter操作，避免内存溢出
    
#     参数:
#         indices: 索引矩阵 (128, N)
#         src: 源矩阵 (128, N)
#         batch_size: 每批处理的列数
#     """
#     N = indices.shape[1]
#     max_index = indices.max().item() + 1
    
#     # 创建目标张量
#     target = torch.zeros(128, max_index, dtype=src.dtype, device=device)
    
#     # 分批处理
#     for start_idx in range(0, N, batch_size):
#         end_idx = min(start_idx + batch_size, N)
        
#         # 提取当前批次
#         batch_indices = indices[:, start_idx:end_idx]
#         batch_src = src[:, start_idx:end_idx]
        
#         # 执行scatter操作
#         target.scatter_(dim=1, index=batch_indices, src=batch_src)
    
#     return target

def split_tensor(tensor, mask):
    
    # 提取关键通道值和普通通道值
    critical_tensor = torch.where(mask != 0, tensor, torch.zeros_like(tensor))
    plain_tensor = torch.where(mask == 0, tensor, torch.zeros_like(tensor))

    return critical_tensor, plain_tensor

def squeeze_tensor(tensor, mask):
    
    # 通过循环获取每行的非零元素并压缩
    squeeze_tensor = torch.zeros(tensor.shape[0], mask[0].sum(), dtype=tensor.dtype, device=device)
    for i in range(tensor.shape[0]):
        non_zero_elements = tensor[i][mask[i]]
        squeeze_tensor[i, :non_zero_elements.shape[0]] = non_zero_elements
    return squeeze_tensor

def local_fp16_to_int8_key(tensor, rate=0.1):
    
    tensor = tensor.to(device)
    channels_data = tensor.flatten(0, 2)
    channels_data = channels_data.transpose(0, 1)
    #获取通道数和数据数
    n = channels_data.shape[0]
    m = channels_data.shape[1]

    #获取关键值索引和关键值掩码
    outliers = rate_detect(channels_data, rate=rate)
    mask = torch.zeros(n, m, dtype=torch.bool, device=device)
    mask.scatter_(dim=1, index=outliers, value=True)

    critical_tensor, plain_tensor = split_tensor(channels_data, mask)
    
    critical_tensor = squeeze_tensor(critical_tensor, mask)
    plain_tensor = squeeze_tensor(plain_tensor, ~mask)
    

    plain_tensor_min = plain_tensor.min(dim=1)[0].view(-1, 1)
    plain_tensor_max = plain_tensor.max(dim=1)[0].view(-1, 1)


    scales = (plain_tensor_max - plain_tensor_min) / 255.0
    scales = scales.to(device)
    zero_point = 0

    plain_tensor = torch.clamp(torch.round(plain_tensor / scales) + zero_point, -128, 127).to(torch.int8)

    return plain_tensor, critical_tensor, mask, scales

def local_fp16_to_int8_value(tensor, rate=0.1):
    # 将token维以外的维度铺展开
    tensor = tensor.to(device)
    t = tensor.transpose(2, 3)
    token_data = t.flatten(0, 2)
    token_data = token_data.transpose(0, 1)
    
    # 使用分位数的方法获取剔除极值后的通道数据
    token_data = replace_top_with_mean(token_data, rate=rate)

    # 计算每个token的最小值和最大值（忽略极值）
    tensor_min = token_data.min(dim=1)[0]
    tensor_max = token_data.max(dim=1)[0]
    
    # 拓展最值张量，使其可以进行广播操作
    tensor_min = tensor_min.view(1, 1, -1, 1)
    tensor_max = tensor_max.view(1, 1, -1, 1)

    scales = (tensor_max - tensor_min) / 255.0
    scales = scales.to(device)
    zero_points = 0
    
    # 量化
    int8_tensor = torch.clamp(torch.round(tensor / scales) + zero_points, -128, 127).to(torch.int8)

    return int8_tensor, scales

# tensor = torch.randn(28, 8, 2000, 128)
# kp, kc, mask, scales = local_fp16_to_int8_key(tensor, rate=0.1)