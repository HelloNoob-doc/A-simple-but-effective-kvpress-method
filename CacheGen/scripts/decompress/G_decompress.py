import numpy as np
import torch
import zipfile
import os
import matplotlib.pyplot as plt

from tqdm import tqdm

encoded_path = '/root/autodl-tmp/CacheGen/encoded'
base_path = '/root/autodl-tmp/CacheGen/decoded'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def unpack_bytes_to_bits(packed_bytes: torch.Tensor, original_shape: tuple):
    """
    将打包的字节数组解包为原始布尔张量。
    参数:
        packed_bytes: 打包后的字节张量 (torch.uint8)。
        original_shape: 原始布尔张量的形状。
    返回:
        bool_tensor: 恢复后的布尔张量。
    """
    total_bits = packed_bytes.numel() * 8
    bool_flat = torch.zeros(total_bits, dtype=torch.bool)
    
    # 将每个字节解包为8个比特
    for i in range(8):
        bit_mask = 1 << (7 - i)
        bool_flat[i::8] = (packed_bytes.view(-1) & bit_mask) != 0
    
    # 裁剪到原始长度并重塑
    orig_len = np.prod(original_shape)
    bool_tensor = bool_flat[:orig_len].reshape(original_shape)
    return bool_tensor

def unpack_int8_to_int4(packed_tensor):

    packed_tensor = torch.from_numpy(packed_tensor)
    # 提取高4位和低4位
    high_bits = (packed_tensor >> 4) & 0x0F
    low_bits = packed_tensor & 0x0F
    # 合并并转换回有符号范围[-8, 7]
    uint4_vals = torch.stack([high_bits, low_bits], dim=-1).flatten(start_dim=-2)
    int4_vals = uint4_vals.to(torch.int8) - 8
    int4_numpy = int4_vals.detach().cpu().numpy()
    
    return int4_numpy

def int8_to_float16(int8_data, scale, zero_point):
    """
    将int8数据转换为float16数据
    :param int8_data: 输入的int8数据
    :param scale: 量化时使用的缩放因子
    :param zero_point: 量化时使用的零点
    :return: 转换后的float16数据
    """
    float32_data = (int8_data - zero_point) * scale
    float16_data = float32_data.astype(np.float16)
    return float16_data

shape_dict = {
    "encoded_kv_0.zip": (28, 2, 8, 5752, 128),
    "encoded_kv_1.zip": (28, 2, 8, 4132, 128),
    "encoded_kv_2.zip": (28, 2, 8, 4563, 128),
    "encoded_kv_3.zip": (28, 2, 8, 1744, 128),
    "encoded_kv_4.zip": (28, 2, 8, 4460, 128),
    "encoded_kv_5.zip": (28, 2, 8, 3016, 128),
    "encoded_kv_6.zip": (28, 2, 8, 5955, 128),
    "encoded_kv_7.zip": (28, 2, 8, 5877, 128),
    "encoded_kv_8.zip": (28, 2, 8, 3647, 128),
    "encoded_kv_9.zip": (28, 2, 8, 4737, 128),
}
for i in tqdm(range(0, 10)):
# i = 0

    file_name = f"encoded_kv_{i}.zip"
    original_shape = shape_dict[file_name]

    if not os.path.exists(f"{base_path}/decoded_kv_{i}"):
        os.mkdir(f"{base_path}/decoded_kv_{i}")
    with zipfile.ZipFile(f"{encoded_path}/{file_name}", 'r') as zip_ref:
        zip_ref.extractall(f"{base_path}/decoded_kv_{i}")

    bin_kp = np.fromfile(f"{base_path}/decoded_kv_{i}/kp.bin", dtype=np.int8).reshape(128, -1)
    bin_v = np.fromfile(f"{base_path}/decoded_kv_{i}/v.bin", dtype=np.int8).reshape(28, 8, -1, 128)
    mask = np.fromfile(f"{base_path}/decoded_kv_{i}/mask.bin", dtype=np.uint8)
    kc = torch.load(f"{base_path}/decoded_kv_{i}/kc.pt").to(device)
    ks = torch.load(f"{base_path}/decoded_kv_{i}/ks.pt").to(device)
    vs = torch.load(f"{base_path}/decoded_kv_{i}/vs.pt").to(device)
    ks = ks.view(128, -1).cpu().numpy()
    vs = vs.view(1, 1, -1, 1).cpu().numpy()
    # bin_kp = unpack_int8_to_int4(bin_kp)
    # bin_v = unpack_int8_to_int4(bin_v)

    mask = torch.from_numpy(mask).to(torch.uint8)
    mask = unpack_bytes_to_bits(mask, (kc.shape[0], kc.shape[1]+bin_kp.shape[1])).to(device)

    kp = int8_to_float16(bin_kp, ks, zero_point=0)
    v = int8_to_float16(bin_v, vs, zero_point=0)
    kp = torch.tensor(kp, dtype=torch.float16).to(device)
    v = torch.tensor(v, dtype=torch.float16).to(device)

    token_num = v.shape[2]
    k = torch.zeros_like(mask, dtype=torch.float16, device=device)
    k = k.masked_scatter(mask, kc)
    k = k.masked_scatter(~mask, kp)
    k = k.transpose(0, 1)
    k = k.reshape(28, 8, -1, 128)

    kv = torch.stack([k, v], dim=1)

    torch.save(kv, f"{base_path}/decoded_kv_{i}.pt")
    print(f"Decoded {file_name} and saved to decoded_kv_{i}.pt")