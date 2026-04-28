import numpy as np
import torch
from tqdm import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base_path = '/root/autodl-tmp/CacheGen/encoded'
target_path = '/root/autodl-tmp/CacheGen/decoded'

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
    "raw_kv_0.pt": (28, 2, 8, 5752, 128),
    "raw_kv_1.pt": (28, 2, 8, 4132, 128),
    "raw_kv_2.pt": (28, 2, 8, 4563, 128),
    "raw_kv_3.pt": (28, 2, 8, 1744, 128),
    "raw_kv_4.pt": (28, 2, 8, 4460, 128),
    "raw_kv_5.pt": (28, 2, 8, 3016, 128),
    "raw_kv_6.pt": (28, 2, 8, 5955, 128),
    "raw_kv_7.pt": (28, 2, 8, 5877, 128),
    "raw_kv_8.pt": (28, 2, 8, 3647, 128),
    "raw_kv_9.pt": (28, 2, 8, 4737, 128),
}
for i in tqdm(range(0, 10)):
    file_name = f"raw_kv_{i}.pt"
    original_shape = shape_dict[file_name]

    bin = np.fromfile(f"{base_path}/encoded_kv_{i}.bin", dtype=np.int8)
    scales = torch.load(f"{base_path}/scales_{i}.pt")
    scales = scales.cpu().view(1, 2, 1, 1, -1).numpy()

    bin = bin.reshape(original_shape)

    decoded_kv = int8_to_float16(bin, scales, zero_point=0)
    decoded_kv = torch.tensor(decoded_kv, dtype=torch.float16)

    torch.save(decoded_kv, f"{target_path}/decoded_kv_{i}.pt")
    print(f"Decoded {file_name} and saved to decoded_kv_{i}.pt")

# for i in tqdm(range(0, 10)):
# # i = 0
#     file_name = f"encoded_kv_{i}.pt"

#     kv = torch.load(f"{base_path}/{file_name}", map_location=device)

#     # 用0值填充新的kv张量
#     mask = torch.load(f"{base_path}/mask_{i}.pt", map_location=device)
#     token_num = mask.shape[0]
#     new_kv = torch.zeros((28, 2, 8, token_num, 128), dtype=torch.float16, device=device)
#     new_kv = new_kv.masked_scatter(mask, kv)

#     torch.save(new_kv, f"{target_path}/decoded_kv_{i}.pt")