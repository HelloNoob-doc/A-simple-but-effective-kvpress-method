
import torch
import os
import glob
import zipfile

from presses.int8_GEAR import local_fp16_to_int8_key, local_fp16_to_int8_value
# from presses.int4_GEAR import local_fp16_to_int4_key, local_fp16_to_int4_value
from tqdm import tqdm

def pack_bits_to_bytes(bool_tensor: torch.Tensor):
    """
    将布尔张量打包为字节数组。
    参数:
        bool_tensor: 值为0或1的布尔张量 (torch.bool)。
    返回:
        packed_bytes: 打包后的字节张量 (torch.uint8)。
        original_shape: 原始张量的形状，用于解包。
    """
    assert bool_tensor.dtype == torch.bool, "输入张量必须是布尔类型"
    
    # 1. 展平并确保长度为8的倍数
    bool_flat = bool_tensor.flatten()
    orig_len = bool_flat.numel()
    padded_len = (orig_len + 7) // 8 * 8  # 向上取整到8的倍数
    padded = torch.zeros(padded_len, dtype=torch.bool)
    padded[:orig_len] = bool_flat
    
    # 2. 重塑为 (N, 8) 的矩阵，便于批量处理
    bool_matrix = padded.view(-1, 8)
    
    # 3. 位打包：将每行的8个比特转换为一个uint8字节
    # 权重向量对应二进制位的位置：2^7, 2^6, ..., 2^0
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8)
    # 将布尔值转换为uint8后与权重相乘并求和
    packed_bytes = (bool_matrix.to(torch.uint8) * weights).sum(dim=1, dtype=torch.uint8)
    
    return packed_bytes


base_path = '/root/autodl-tmp/CacheGen/raw'
target_path = '/root/autodl-tmp/CacheGen/encoded'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for i in tqdm(range(0, 10)):
# i = 0
    
    file_name = f"raw_kv_{i}.pt"
    encoded_name = f"encoded_kv_{i}"

    kv = torch.load(f"{base_path}/{file_name}", map_location=device)

    #分别加载k和v
    k = kv[:, 0, :, :, :]
    v = kv[:, 1, :, :, :]

    #将k和v量化为int4格式
    k_plain, k_critical, mask, scales_k = local_fp16_to_int8_key(k, rate=0.1)
    # k_plain, k_critical, mask, scales_k = local_fp16_to_int4_key(k)
    squeezed_mask = pack_bits_to_bytes(mask)
    v, scales_v = local_fp16_to_int8_value(v, rate=0.4)
    # v, scales_v = local_fp16_to_int4_value(v)
    # print("k_plain.shape", k_plain.shape)
    # print("k_critical.shape", k_critical.shape)
    # print("scales_k.shape", scales_k.shape)
    # print("v.shape", v.shape)
    # print("scales_v.shape", scales_v.shape)
    # print("mask.shape", mask.shape)

    #分别将这六个数据写入pt文件或bin文件
    encoded_folder = f"{target_path}/{encoded_name}"
    if not os.path.exists(encoded_folder):
        os.mkdir(encoded_folder)
    with open(encoded_folder + "/kp.bin", "wb") as f:
        f.write(k_plain.cpu().numpy().tobytes()) 
    with open(encoded_folder + "/v.bin", "wb") as f:
        f.write(v.cpu().numpy().tobytes()) 
    with open(encoded_folder + "/mask.bin", "wb") as f:
        f.write(squeezed_mask.cpu().numpy().tobytes())
    torch.save(k_critical, encoded_folder + "/kc.pt")
    torch.save(scales_k, encoded_folder + "/ks.pt")
    torch.save(scales_v, encoded_folder + "/vs.pt")

    def pack_model_files(file_paths, output_zip):
        with zipfile.ZipFile(output_zip, 'w') as zipf:
            for file in file_paths:
                # 将文件写入压缩包，arcname参数可以控制压缩包内的路径结构
                zipf.write(file, arcname=os.path.basename(file))

    model_files = glob.glob(f'{encoded_folder}/*.pt') + glob.glob(f'{encoded_folder}/*.bin')
    pack_model_files(model_files, f'{target_path}/{encoded_name}.zip')