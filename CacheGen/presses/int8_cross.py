import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def rate_detect_2d(tensor, rate=0.1):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 先获取tensor大小
    shape = tensor.shape
    tensor_ = tensor.transpose(1, 3)
    tensor_ = tensor_.flatten(0, 1)
    
    # 创建二维最值张量
    mmax, _ = torch.max(tensor, dim=1, keepdim=False)
    mmax, _ = torch.max(mmax, dim=1, keepdim=False)
    mmin, _ = torch.min(tensor, dim=1, keepdim=False)
    mmin, _ = torch.min(mmin, dim=1, keepdim=False)
    
    # 获取一维的topk indice并构建mask张量
    mmax = mmax.flatten(0, 1)
    mmin = mmin.flatten(0, 1)
    k = int((rate / 2) * (mmax.shape[0]))
    _, indices1 = torch.topk(mmax, k=k, largest=True)
    _, indices2 = torch.topk(mmin, k=k, largest=False)
    indices = torch.cat((indices1, indices2), dim=0)
    indices = torch.unique(indices)
    mask = torch.zeros_like(mmax, dtype=torch.bool)
    mask_ = torch.zeros_like(mmax)
    mask = torch.scatter(mask, 0, indices, True)
    mask_ = torch.scatter(mask, 0, indices, 1)
    real_rate = mask.sum()
    mask = mask.view(-1, 1, 1)

    # 获取反indices，便于后续压缩
    # 将布尔张量转换为浮点张量
    mask_float = mask_.float()
    
    # 获取反indices，便于后续压缩
    inverse_indices = torch.where(mask_ == 0)[0]
    
    return tensor_, indices, inverse_indices, mask

def squeeze_tensor(tensor, indices):
    return torch.index_select(tensor, 0, indices)

def cross_local_fp16_to_int8(tensor, rate=0.1):

    # 获取张量掩码
    m, indices, inverse_indices, mask = rate_detect_2d(tensor, rate)

    # 获取关键稀疏矩阵和普通值矩阵
    critical_m = m * mask
    plain_m = m * (~mask)

    # 压缩全0行
    critical_m = squeeze_tensor(critical_m, indices)
    plain_m = squeeze_tensor(plain_m, inverse_indices)

    # 对plain_m进行量化操作
    maxes, _ = torch.max(plain_m, dim=1)
    maxes, _ = torch.max(maxes, dim=1)
    mins, _ = torch.min(plain_m, dim=1)
    mins, _ = torch.min(mins, dim=1)
    scales = (maxes - mins) / 255.0
    scales = scales.view(-1, 1, 1)

    plain_m = torch.clamp(torch.round(plain_m / scales), -128, 127).to(torch.int8)

    return plain_m, critical_m, scales, mask

# a = torch.rand(120, 20, 40, 128).to(device)
# a, b, c, d = cross_local_fp16_to_int8(a)
# print(a.shape)

