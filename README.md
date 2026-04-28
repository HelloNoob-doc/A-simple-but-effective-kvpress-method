## 环境配置
大体环境与之前相同，仅在env.yaml中添加了      
- tqdm
- zstandard

```
conda env create -f env.yaml
conda activate tensoroffloader
```

## 设计思路
  采用的算法是部分量化，处理矩阵均是使用的pytorch的向量化方法，最大程度地避免使用python循环。<br>

  算法主要是将高维矩阵的head维和channel维合并，然后在剩余维度中分别挑选最大值和最小值，由此形成两个个二维矩阵，再使用分位数的方法获取一定百分比(默认0.1)的最大和最小关键行，将这些行的索引拼接并去重。对于这些索引的值保留全精度，其余值(平凡值)则使用分组量化，即在head和channel拼接而成的维度上，分别计算每行的最大最小值，用最大最小差值除以255.0或15.0获取每行的放缩系数(scales)并对每行进行放缩。这样就可以把关键值和平凡值的0行都去掉，关键值保存至pt文件，平凡值通过clamp转化为int8或int4数据后保存至bin文件，同时保存scales至pt文件。获得这些文件后，将bin文件使用lstd算法无损压缩成zst文件，然后将所有文件打包。<br>

  int8和int4的量化都进行了实现，在给出的10个样例中，相比未压缩的情况，int8的压缩率为0.45，F1分数与未压缩完全相同，RMSE分数则达到了0.08，int4的压缩率为0.21，F1分数仅有doc_7分数为0.0，其他均与未压缩完全相同，RMSE分数达到1.22.<br>

  我所选取的算法的优势在于数据相似度大，说明在利用kv缓存矩阵的数据特点的前提下原kv缓存的信息是高效地保存到了压缩文件中，所以模型准确率高，并且由于无损压缩在数据长度越小的情况下效果越好，所以压缩率是随着量化程度成平方级增长的。而缺点则是压缩和解压时间相比稀疏kv缓存较长，并且压缩率达不到稀疏kv缓存那么高。

## 代码框架
新添加了presses文件夹作为压缩算法的实现库，添加了scripts文件夹，其中包含了draw、compress、decompress的脚本，draw脚本则是采样解码后的kv缓存和原kv缓存在channel维度上对比并绘图，保存在images文件夹中，在presses、compress、decompress文件夹中可以看到很多的实现，其中很多都是在探索过程中实现的简单的算法，这些算法在低压缩率的情况下准确率都达不到要求，所以无需测试这些代码，主要的实现是int8_cross.py，Mcompress.py，Mdecompress.py对应int8的量化实现；int4_cross.py，Mcompress_int4.py，Mdecompress_in4.py对应int4的量化实现。<br>

我觉得int4的量化应该更适合实际使用。<br>

ps：encoded文件格式是zip文件

## HOW TO RUN
！raw文件已清空，请自行导入raw文件

1.压缩
```
python -m scripts.compress.Mcompress
#或
python -m scripts.compress.Mcompress_int4
```
默认的处理文件范围为0-9doc，如果要修改范围，则在这两个脚本中把循环中的tqdm(range(0, 10))修改为对应的范围。

2.解压
```
python -m scripts.decompress.Mdecompress
#或
python -m scripts.decompress.Mdecompress_int4
```
默认的处理文件范围为0-9doc，如果要修改范围，则在这两个脚本中把循环中的tqdm(range(0, 10))修改为对应的范围。

在各个脚本中，base路径已经修改为了相对路径，若出现文件或路径不存在问题，可以看看这些脚本中的路径是否正确。

3.测试
同原代码，已将encoded文件格式改为.zip
不过我将代码中的src/utils.py的模型路径更改为了我的路径，请根据自己的模型路径更改
```
python run_cachegen_from_decoded_kv.py --model_id Qwen/Qwen3-1.7B --start 0 --end 50 --num_gpus 1 --results_str result --results_dir ./tqa_result --dataset_name tqa_qwen --calculate_metric 1
```