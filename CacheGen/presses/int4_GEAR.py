import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def replace_top_with_mean_1d(tensor, rate=0.1):
    n = tensor.shape[0]
    half_rate = rate / 2
    k = int(n * half_rate)
    topk_values, topk_indices = torch.topk(tensor, k)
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

def pack_int4_to_int8(int4_tensor):
    """
    将值域为[-8, 7]的int4张量打包到int8中。
    假设int4_tensor的形状为(..., N)，且N为偶数。
    打包后，最后维度的尺寸减半。
    """
    # 确保值在合法范围内并转换为int8
    int4_clamped = int4_tensor.clamp(-8, 7).to(torch.int8)
    # 将值从[-8,7]映射到[0,15]的无符号4位范围，便于打包
    uint4_data = (int4_clamped + 8).to(torch.uint8)
    
    # 重塑张量，将最后两个维度合并以进行打包
    orig_shape = uint4_data.shape
    assert orig_shape[-1] % 2 == 0, "最后一个维度必须是偶数以便打包到int8"
    packed_shape = orig_shape[:-1] + (orig_shape[-1] // 2,)
    
    # 重塑为(..., N/2, 2)并打包
    uint4_reshaped = uint4_data.view(*orig_shape[:-1], -1, 2)
    # 将两个4位值打包到一个8位字节中：高4位是第一个值，低4位是第二个值
    packed_tensor = (uint4_reshaped[..., 0] << 4) | uint4_reshaped[..., 1]
    
    return packed_tensor.view(packed_shape).to(torch.int8)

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

def local_fp16_to_int4_key(tensor, rate=0.1):
    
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


    scales = (plain_tensor_max - plain_tensor_min) / 15.0  # INT4有符号范围是[-8,7]，共16个值，跨度是15
    # 量化：得到在[-8, 7]范围内的整数
    int4_vals = torch.clamp(torch.round(plain_tensor / scales), -8, 7)
    # 打包
    plain_tensor = pack_int4_to_int8(int4_vals)
    return plain_tensor, critical_tensor, mask, scales

def local_fp16_to_int4_value(tensor, rate=0.1):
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

    scales = (tensor_max - tensor_min) / 15.0  # INT4有符号范围是[-8,7]，共16个值，跨度是15
    # 量化：得到在[-8, 7]范围内的整数
    int4_vals = torch.clamp(torch.round(tensor / scales), -8, 7)
    # 打包
    packed_tensor = pack_int4_to_int8(int4_vals)
    return packed_tensor, scales

# tensor = torch.randn(28, 8, 2000, 128)
# tensor1, tensor2, scales, mask = local_fp16_to_int4_key(tensor, rate=0.1)
# print(tensor1.shape)