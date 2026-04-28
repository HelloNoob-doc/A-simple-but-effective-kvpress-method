import gc
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm

base_path = '/root/autodl-tmp/CacheGen/raw'
target_path = '/root/autodl-tmp/CacheGen/images/overlook'

# for i in tqdm(range(0, 10)):
i = 8
file_name = f"raw_kv_{i}.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

kv = torch.load(f"{base_path}/{file_name}", map_location=device)

#分别加载k和v
k = kv[:, 0, :, :, :]
v = kv[:, 1, :, :, :]

#直接将k和v展平
k_flat = k.flatten(0, 3)
v_flat = v.flatten(0, 3)

figure, axes = plt.subplots(1, 2, figsize=(12, 6))

# 绘制 k 的分布图
axes[0].plot(k_flat.cpu().numpy(), label='value', color='blue')
axes[0].set_title('Distribution of k values')
axes[0].set_xlabel('x')
axes[0].set_ylabel('k values')

# 绘制 v 的分布图
axes[1].plot(v_flat.cpu().numpy(), label='value', color='red', alpha=0.7)
axes[1].set_title('Distribution of v values')
axes[1].set_xlabel('x')
axes[1].set_ylabel('v values')

# 调整布局
plt.tight_layout()
# 保存图像
plt.savefig(target_path + f'/kv_spread_{i}.png', dpi=300)
plt.close()
plt.clf()


    # #将所需要研究的维度换到最后一个维度
    # k = k.transpose(3, 3)
    # v = v.transpose(3, 3)

    #将其他维度展平，取研究维度最值
    # k_min = k.flatten(0, 2).min(dim=0)[0]
    # k_max = k.flatten(0, 2).max(dim=0)[0]
    # k_max_abs = torch.abs(k_max)
    # k_min_abs = torch.abs(k_min)
    # k_abs = torch.max(k_max_abs, k_min_abs)
    # k_var = torch.var(k_abs, dim=0)

    # v_min = v.flatten(0, 2).min(dim=0)[0]
    # v_max = v.flatten(0, 2).max(dim=0)[0]
    # v_max_abs = torch.abs(v_max)
    # v_min_abs = torch.abs(v_min)
    # v_abs = torch.max(v_max_abs, v_min_abs)
    # v_var = torch.var(v_abs, dim=0)

    # # 转换为 numpy 数组
    # k_min_np = k_min.numpy()
    # k_max_np = k_max.numpy()

    # v_min_np = v_min.numpy()
    # v_max_np = v_max.numpy()

    # def z_score_detect(data, threshold=3):
    #     mean = torch.mean(data)
    #     std = torch.std(data)
    #     z_scores = (data - mean) / std
    #     outliers = torch.abs(z_scores) > threshold
    #     return outliers

    #使用阈值的方法筛选通道
    # channels = []

    # for i in range(k_abs.shape[0]):
    #     if k_abs[i] > 100:
    #         channels.append(i)

    # print(channels)

    #使用z-score的方法筛选通道
    # channels = []
    # outliers = z_score_detect(k_abs)
    # for i in range(k_abs.shape[0]):
    #     if outliers[i]:
    #         channels.append(i)
    # print(channels)

    # 所有通道均剔除极值
    # channels = list(range(k_abs.shape[0]))

    # map = k.flatten(0, 2)
    # map = map.transpose(0, 1)

    # def z_score_detect(data, threshold=3):
    #     mean = torch.mean(data)
    #     std = torch.std(data)
    #     z_scores = (data - mean) / std
    #     outliers = torch.abs(z_scores) > threshold
    #     return outliers

    # for i in tqdm.tqdm(channels):
        # print(f"Painting the {i}-th channel's k value distribution...")

        # y = map[i]
        # # outliers = z_score_detect(y)
        # # filtered_y = y[~outliers]

        # # 设置图像大小
        # plt.figure(figsize=(8, 6))

        # # 绘制 k 的最大值和最小值
        # plt.subplot(1, 2, 1)
        # plt.plot(y, label='value', color='blue')
        # plt.title('K\'s min and max values for each channel')
        # plt.xlabel('different samples')
        # plt.ylabel('values')
        # plt.legend(loc='upper right')  # 显式指定图例位置
        # plt.grid(True)
        # # 调整布局
        # plt.tight_layout()

        # plt.subplot(1, 2, 2)
        # plt.plot(filtered_y, label='value', color='blue')
        # plt.title('K\'s min and max values for each channel after z-score filtering')
        # plt.xlabel('different samples')
        # plt.ylabel('values')
        # plt.legend(loc='upper right')  # 显式指定图例位置
        # plt.grid(True)
        # # 调整布局
        # plt.tight_layout()

        # # 保存图像
        # img_path = '/home/huan/projects/kv_compression/CacheGen/images/double_z_score_result/channel'
        # plt.savefig(img_path + f'/k_channel_filtered_{i}.png', dpi=300)

        #     # 关闭图像以释放内存
        # plt.close()
        
        # # 清理内存
        # del y, outliers, filtered_y
        # gc.collect()


    # # 设置图像大小
    # plt.figure(figsize=(8, 6))

    # # 绘制 k 的最大值和最小值
    # plt.subplot(1, 2, 1)
    # plt.plot(k_min_np, label='min', color='blue')
    # plt.plot(k_max_np, label='max', color='red')
    # plt.title('K\'s min and max values for each channel')
    # plt.xlabel('channels')
    # plt.ylabel('values')
    # plt.legend()
    # plt.grid(True)

    # # 绘制 v 的最大值和最小值
    # plt.subplot(1, 2, 2)
    # plt.plot(v_min_np, label='min', color='blue')
    # plt.plot(v_max_np, label='max', color='red')
    # plt.title('V\'s min and max values for each channel')
    # plt.xlabel('channels')
    # plt.ylabel('values')
    # plt.legend()
    # plt.grid(True)

    # # 调整布局
    # plt.tight_layout()

    # # 保存图像
    # plt.savefig('kv_channel_stats.png', dpi=300)

    # # 显示图像
    # plt.show()

    # print(f"k 的方差: {k_var}")
    # print(f"v 的方差: {v_var}")