import torch
from presses.int8_2 import local_fp16_to_int8
from presses.knorm_press import knorm_press
from tqdm import tqdm

base_path = '/root/autodl-tmp/CacheGen/raw'
target_path = '/root/autodl-tmp/CacheGen/encoded'

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

for i in tqdm(range(0, 10)):
# i = 0

    file_name = f"raw_kv_{i}.pt"
    encoded_name = f"encoded_kv_{i}.pt"

    kv = torch.load(f"{base_path}/{file_name}", map_location=device)

    #分别加载k和v
    k = kv[:, 0, :, :, :]
    v = kv[:, 1, :, :, :]

    #将k和v量化为int8格式
    k, scales_k = local_fp16_to_int8(k)
    v, scales_v = local_fp16_to_int8(v)

    #将k和v重新合并
    kv = torch.stack([k, v], dim=1)
    scales = torch.stack([scales_k, scales_v], dim=1)

    # #直接对kv进行压缩
    # kv, mask = knorm_press(kv, rate=0.8)

    # 将kv写入bin文件
    with open(f"{target_path}/{encoded_name}", "wb") as f:
        f.write(kv.cpu().numpy().tobytes()) 

    # # 将kv保存至pt文件
    # torch.save(kv, f"{target_path}/{encoded_name}")

    # # mask保存至pt文件
    # torch.save(mask, f"{target_path}/mask_{i}.pt")

    torch.save(scales, f"{target_path}/scales_{i}_1.pt")