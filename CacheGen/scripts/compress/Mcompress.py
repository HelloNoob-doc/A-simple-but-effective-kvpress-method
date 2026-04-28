
import torch
import os
import glob
import zipfile
import shutil

from presses.int8_cross import cross_local_fp16_to_int8
from tqdm import tqdm
from presses.lstd import compress_bin_file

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

base_path = './raw'
target_path = './encoded'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for i in tqdm(range(0, 10)):
# i = 0
    
    file_name = f"raw_kv_{i}.pt"
    encoded_name = f"encoded_kv_{i}"

    kv = torch.load(f"{base_path}/{file_name}", map_location=device)

    # 分别加载k和v
    k = kv[:, 0, :, :, :]
    v = kv[:, 1, :, :, :]

    # 将k和v量化为int4格式
    kp, kc, ks, km = cross_local_fp16_to_int8(k, rate=0.1)
    # k_plain, k_critical, mask, scales_k = local_fp16_to_int4_key(k)
    vp, vc, vs, vm = cross_local_fp16_to_int8(v, rate=0.1)
    # v, scales_v = local_fp16_to_int4_value(v)

    # 把mask张量转化为1bit量
    km = pack_bits_to_bytes(km)
    vm = pack_bits_to_bytes(vm)

    # 分别将这八个数据写入pt文件或bin文件
    encoded_folder = f"{target_path}/{encoded_name}"
    if not os.path.exists(encoded_folder):
        os.mkdir(encoded_folder)
    with open(encoded_folder + "/kp.bin", "wb") as f:
        f.write(kp.cpu().numpy().tobytes()) 
    with open(encoded_folder + "/vp.bin", "wb") as f:
        f.write(vp.cpu().numpy().tobytes()) 
    with open(encoded_folder + "/km.bin", "wb") as f:
        f.write(km.cpu().numpy().tobytes())
    with open(encoded_folder + "/vm.bin", "wb") as f:
        f.write(vm.cpu().numpy().tobytes())
    torch.save(kc, encoded_folder + "/kc.pt")
    torch.save(vc, encoded_folder + "/vc.pt")
    torch.save(ks, encoded_folder + "/ks.pt")
    torch.save(vs, encoded_folder + "/vs.pt")
    torch.save(kv.shape, encoded_folder + "/s.pt")
    torch.save(kp.shape[0], encoded_folder + "/kps.pt")
    torch.save(vp.shape[0], encoded_folder + "/vps.pt")
    zst1 = compress_bin_file(encoded_folder + "/kp.bin")
    zst2 = compress_bin_file(encoded_folder + "/vp.bin")
    os.remove(encoded_folder + "/kp.bin")
    os.remove(encoded_folder + "/vp.bin")

    def pack_model_files(file_paths, output_zip):
        with zipfile.ZipFile(output_zip, 'w') as zipf:
            for file in file_paths:
                # 将文件写入压缩包，arcname参数可以控制压缩包内的路径结构
                zipf.write(file, arcname=os.path.basename(file))

    model_files = glob.glob(f'{encoded_folder}/*.pt') + glob.glob(f'{encoded_folder}/*.bin') +  glob.glob(f'{encoded_folder}/*.zst')
    pack_model_files(model_files, f'{target_path}/{encoded_name}.zip')

    # 删除整个文件夹及其内容
    shutil.rmtree(f'{encoded_folder}')