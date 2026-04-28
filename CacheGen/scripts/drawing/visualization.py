import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

base_path = '/root/autodl-tmp/CacheGen/images/raw_decoded'

# for i in tqdm(range(10)):
i = 0
raw_kv = torch.load(f"./raw/raw_kv_{i}.pt")
decoded_kv = torch.load(f"./decoded/decoded_kv_{i}.pt")
for t in range(0, 10):
    raw_k_sample = raw_kv[20, 0, 0, 500 * t, :]
    raw_v_sample = raw_kv[20, 1, 0, 500 * t, :]
    decoded_k_sample = decoded_kv[20, 0, 0, 500 * t, :]
    decoded_v_sample = decoded_kv[20, 1, 0, 500 * t, :]

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(raw_k_sample.cpu().numpy(), label='Raw K')
    plt.plot(decoded_k_sample.cpu().numpy(), label='Decoded K', linestyle='dashed')
    plt.title(f'Comparison of Raw and Decoded K (Sample {t})')
    plt.xlabel('Dimension')
    plt.ylabel('Value')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(raw_v_sample.cpu().numpy(), label='Raw V')
    plt.plot(decoded_v_sample.cpu().numpy(), label='Decoded V', linestyle='dashed')
    plt.title(f'Comparison of Raw and Decoded V (Sample {t})')
    plt.xlabel('Dimension')
    plt.ylabel('Value')
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"{base_path}/kv_comparison_{t}.png")
    plt.close()
    plt.clf()
