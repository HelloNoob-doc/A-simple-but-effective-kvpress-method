import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def z_score_detect(data, threshold=3):
    mean = torch.mean(data)
    std = torch.std(data)
    z_scores = (data - mean) / std
    outliers = torch.abs(z_scores) > threshold
    return outliers

def fp16_to_int8(fp16_tensor):
    # 计算数据范围
    min_val = fp16_tensor.min()
    max_val = fp16_tensor.max()
    
    # 计算缩放因子
    scale = (max_val - min_val) / 255
    zero_point = 0
    
    # 量化为INT8
    int8_tensor = torch.clamp(torch.round(fp16_tensor / scale + zero_point), -128, 127)
    return int8_tensor

#定义一个函数，将float16张量按通道获取忽略极值的scale并进行量化
def local_fp16_to_int8_0(float16_tensor, axis=1):

    #将channel维以外的维度铺展开
    channels_data = float16_tensor.flatten(0, 2)
    channels_data = channels_data.transpose(0, 1)

    #使用z_score的方法获取剔除极值后的通道数据
    for i in range(channels_data.shape[0]):
        outliers = z_score_detect(channels_data[i])

        #用去极值后的平均值填充极值
        channel_data = channels_data[i][~outliers]
        mean = torch.mean(channel_data)
        for j in range(channels_data[i].shape[0]):
            if outliers[j]:
                channels_data[i][j] = mean

    #计算每个通道的最小值和最大值（忽略极值）
    tensor_min = channels_data.min(dim=1)[0]
    tensor_max = channels_data.max(dim=1)[0]
    
    #拓展最值张量，使其可以进行广播操作
    tensor_min = tensor_min.view(1, 1, 1, -1)
    tensor_max = tensor_max.view(1, 1, 1, -1)
    print(tensor_min.shape)

    scales = (tensor_max - tensor_min) / 255.0
    zero_points = 0
    
    # 量化
    int8_tensor = torch.clamp(torch.round(float16_tensor / scales) + zero_points, -128, 127).to(torch.int8)
    
    return int8_tensor

def local_fp16_to_int8(float16_tensor, axis=1):
    """优化版float16到int8量化函数"""
    # 获取张量形状信息
    batch_size, channels, height, width = float16_tensor.shape

    #将channel维以外的维度铺展开
    channels_data = float16_tensor.flatten(0, 2)
    channels_data = channels_data.transpose(0, 1)

    # 批量计算z-score并检测异常值
    outliers = z_score_detect(channels_data)
    
    # 计算非异常值的均值
    # 使用掩码计算均值，避免创建新的张量
    masked_data = torch.where(outliers, torch.zeros_like(channels_data), channels_data)
    non_outlier_count = (~outliers).sum(dim=0, keepdim=True)
    mean = masked_data.sum(dim=0, keepdim=True) / (non_outlier_count + 1e-8)
    
    # 用均值填充异常值
    channels_data = torch.where(outliers, mean, channels_data)
    
    # 计算每个通道的最小值和最大值
    tensor_min = channels_data.min(dim=1)[0]
    tensor_max = channels_data.max(dim=1)[0]
    
    # 调整形状以支持广播
    tensor_min = tensor_min.view(1, 1, 1, -1)
    tensor_max = tensor_max.view(1, 1, 1, -1)
    
    # 计算缩放因子
    scales = (tensor_max - tensor_min) / 255.0
    
    # 量化
    int8_tensor = torch.clamp(torch.round(float16_tensor / scales), -128, 127).to(torch.int8)
    
    return int8_tensor, scales