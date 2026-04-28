#!/usr/bin/env python3
"""
Zstd算法处理.bin文件的Python脚本
功能：压缩、解压.bin文件，支持流式处理和大文件
"""

import zstandard as zstd
import os
import sys
import argparse
from pathlib import Path

def compress_bin_file(input_path: str, output_path: str = None, level: int = 3) -> str:
    """
    压缩.bin文件（适用于中小文件，一次性读入内存）
    
    :param input_path: 输入.bin文件路径
    :param output_path: 输出.zst文件路径，默认为输入文件路径加.zst后缀
    :param level: 压缩级别 (1-22)，1最快，22压缩率最高
    :return: 输出文件路径
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    
    if output_path is None:
        output_path = input_path + '.zst'
    
    # 创建压缩器[10](@ref)
    compressor = zstd.ZstdCompressor(level=level)
    
    # 读取原始文件
    with open(input_path, 'rb') as f_in:
        original_data = f_in.read()
    
    # 压缩数据
    compressed_data = compressor.compress(original_data)
    
    # 写入压缩文件
    with open(output_path, 'wb') as f_out:
        f_out.write(compressed_data)
    
    # 计算并显示压缩信息
    original_size = os.path.getsize(input_path)
    compressed_size = os.path.getsize(output_path)
    compression_ratio = (1 - compressed_size / original_size) * 100
    
    return output_path

def decompress_zst_file(input_path: str, output_path: str = None) -> str:
    """
    解压.zst文件为.bin文件
    
    :param input_path: 输入.zst文件路径
    :param output_path: 输出.bin文件路径，默认为去除.zst后缀
    :return: 输出文件路径
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    
    if output_path is None:
        if input_path.endswith('.zst'):
            output_path = input_path[:-4]
        else:
            output_path = input_path + '.decompressed.bin'
    
    decompressor = zstd.ZstdDecompressor()
    
    # 读取压缩文件
    with open(input_path, 'rb') as f_in:
        compressed_data = f_in.read()
    
    # 解压数据
    decompressed_data = decompressor.decompress(compressed_data)
    
    # 写入解压文件
    with open(output_path, 'wb') as f_out:
        f_out.write(decompressed_data)
    
    compressed_size = os.path.getsize(input_path)
    decompressed_size = os.path.getsize(output_path)
    
    return output_path

# file = "/root/autodl-tmp/CacheGen/encoded/encoded_kv_0/vp.bin"
# out = compress_bin_file(file, level=3)
# out = decompress_zst_file(out)