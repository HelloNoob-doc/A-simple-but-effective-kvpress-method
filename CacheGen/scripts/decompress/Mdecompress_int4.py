import numpy as np
import torch
import zipfile
import os
import shutil
import matplotlib.pyplot as plt

from tqdm import tqdm
from presses.lstd import decompress_zst_file

encoded_path = './encoded'
base_path = './decoded'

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

def int8_to_float16(int8_data, scale, zero_point=0):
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

def unpack_int4_to_int8(packed_tensor):

    packed_tensor = torch.from_numpy(packed_tensor)
    # 提取高4位和低4位
    high_bits = (packed_tensor >> 4) & 0x0F
    low_bits = packed_tensor & 0x0F
    # 合并并转换回有符号范围[-8, 7]
    uint4_vals = torch.stack([high_bits, low_bits], dim=-1).flatten(start_dim=-2)
    int4_vals = uint4_vals.to(torch.int8) - 8
    int4_numpy = int4_vals.detach().cpu().numpy()
    
    return int4_numpy

for i in tqdm(range(0, 10)):
# i = 0

    file_name = f"encoded_kv_{i}.zip"

    if not os.path.exists(f"{base_path}/decoded_kv_{i}"):
        os.mkdir(f"{base_path}/decoded_kv_{i}")
    with zipfile.ZipFile(f"{encoded_path}/{file_name}", 'r') as zip_ref:
        zip_ref.extractall(f"{base_path}/decoded_kv_{i}")

    # 读取所有值
    km = np.fromfile(f"{base_path}/decoded_kv_{i}/km.bin", dtype=np.uint8)
    vm = np.fromfile(f"{base_path}/decoded_kv_{i}/vm.bin", dtype=np.uint8)
    kc = torch.load(f"{base_path}/decoded_kv_{i}/kc.pt").to(device)
    vc = torch.load(f"{base_path}/decoded_kv_{i}/vc.pt").to(device)
    ks = torch.load(f"{base_path}/decoded_kv_{i}/ks.pt").to(device)
    vs = torch.load(f"{base_path}/decoded_kv_{i}/vs.pt").to(device)
    s = torch.load(f"{base_path}/decoded_kv_{i}/s.pt")
    kps = torch.load(f"{base_path}/decoded_kv_{i}/kps.pt")
    vps = torch.load(f"{base_path}/decoded_kv_{i}/vps.pt")
    h, d1, d2, channel = s[0], s[2], s[3], s[4]
    bin1 = decompress_zst_file(f"{base_path}/decoded_kv_{i}/kp.bin.zst")
    bin2 = decompress_zst_file(f"{base_path}/decoded_kv_{i}/vp.bin.zst")
    bin_kp = np.fromfile(bin1, dtype=np.int8).reshape(kps, d2, -1)
    bin_vp = np.fromfile(bin2, dtype=np.int8).reshape(vps, d2, -1)
    bin_kp = unpack_int4_to_int8(bin_kp)
    bin_vp = unpack_int4_to_int8(bin_vp)
    # 删除整个文件夹及其内容
    shutil.rmtree(f"{base_path}/decoded_kv_{i}")

    # 第一步，反量化
    ks = ks.cpu().numpy()
    vs = vs.cpu().numpy()
    kp = int8_to_float16(bin_kp, ks)
    vp = int8_to_float16(bin_vp, vs)
    kp = torch.from_numpy(kp).to(device)
    vp = torch.from_numpy(vp).to(device)

    # 第二步，处理km和vm
    km = torch.from_numpy(km).to(torch.uint8)
    km = unpack_bytes_to_bits(km, [h*channel]).to(device)
    vm = torch.from_numpy(vm).to(torch.uint8)
    vm = unpack_bytes_to_bits(vm, [h*channel]).to(device)
    km = km.view(-1, 1, 1)
    vm = vm.view(-1, 1, 1)

    # 第三步，构建新向量拼接pc
    k = torch.zeros((h*channel, d2, d1), dtype=torch.float16, device=device)
    v = torch.zeros((h*channel, d2, d1), dtype=torch.float16, device=device)
    km = km.squeeze()
    k_indices = torch.where(km)[0]
    k[k_indices] = kc
    k_inverse_indices = torch.where(~km)[0]
    k[k_inverse_indices] = kp
    v_indices = torch.where(vm)[0]
    v[v_indices] = vc
    v_inverse_indices = torch.where(~vm)[0]
    v[v_inverse_indices] = vp

    # 第三步，将kv通过逆操作复原
    k = k.view(h, channel, d2, d1)
    v = v.view(h, channel, d2, d1)
    k = k.transpose(1, 3)
    v = v.transpose(1, 3)

    # 第四步，拼接kv
    kv = torch.stack([k, v], dim=1)

    torch.save(kv, f"{base_path}/decoded_kv_{i}.pt")