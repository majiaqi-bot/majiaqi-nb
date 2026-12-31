# 实验二 图像增强与滤波

姓名 文天翔    学号 202410315037    班级 人工智能242

课程 计算机视觉    实验日期 2026年12月31日

## 一 实验目的

学会使用OpenCV完成图像读取、颜色空间转换、噪声添加和滤波处理，理解椒盐噪声与高斯噪声的特点，比较均值、中值和高斯滤波的去噪效果，并手动实现彩色图像的中值滤波。

## 二 实验内容

### 1 实验环境与原始图像

实验使用Python 3.11.17、OpenCV 4.12.0、NumPy、Matplotlib和scikit-image，在Windows环境中运行。原始图像尺寸为1920×1440，三通道BGR格式。

![图1 原始图像 BGR转换RGB及灰度图](./截图/01_颜色空间转换.png)

图1 原始图像 BGR转换RGB及灰度图

OpenCV按BGR顺序存储；显示前转换为RGB可避免红蓝通道顺序与Matplotlib显示约定不一致。灰度转换把三个颜色通道映射为一个亮度通道，便于后续观察结构和噪声。

```python
img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
(b, g, r) = img[100, 100]
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
```

本次实际运行读取到坐标\[100,100\]的BGR值为\[255, 255, 255\]。

### 2 添加椒盐噪声与高斯噪声

在RGB图像基础上，使用random\_noise分别添加椒盐噪声和高斯噪声。椒盐噪声把部分像素替换为极端黑白或彩色点；高斯噪声在像素上叠加连续随机偏差。

![图2 原图 椒盐噪声与高斯噪声对比](./截图/02_噪声对比.png)

图2 原图 椒盐噪声与高斯噪声对比

```python
sp_noise_img = random_noise(rgb_img, mode="s&p", amount=0.4, rng=rng)
gus_noise_img = random_noise(rgb_img, mode="gaussian", mean=0.2, var=0.03, rng=rng2)
```

椒盐噪声amount为0.4，高斯噪声均值0.2、方差0.03。噪声参数会直接影响滤波效果，因此比较结论限定在本次设置下。

### 3 三种滤波方法对比

对两种噪声分别使用5×5均值滤波、中值滤波和高斯滤波。均值滤波用邻域平均值平滑；中值滤波用邻域中位数替换像素；高斯滤波按高斯核加权平均。

![图3 椒盐噪声与高斯噪声的三种滤波结果](./截图/03_滤波对比.png)

图3 椒盐噪声与高斯噪声的三种滤波结果

```python
mean_sp = cv2.blur(sp_noise_img, (5, 5))
mid_sp = cv2.medianBlur((sp_noise_img*255).astype(np.uint8), 5)
gauss_sp = cv2.GaussianBlur((sp_noise_img*255).astype(np.uint8), (5, 5), 0)
```

椒盐噪声包含孤立突变点，中值滤波能够抑制极端值并保留边缘；均值和高斯滤波容易产生散斑或边缘模糊。高斯噪声是连续扰动，均值和高斯滤波更适合平滑。

| 噪声类型 | 均值滤波 | 中值滤波 | 高斯滤波 | 观察结论 |
| --- | --- | --- | --- | --- |
| 椒盐噪声 | 仍有散点 | 孤立点显著减少 | 散点较多且边缘变软 | 中值滤波更适合 |
| 高斯噪声 | 整体平滑 | 有一定抑制 | 平滑自然 | 均值或高斯滤波更适合 |

### 4 手动实现彩色中值滤波

手动实现使用5×5窗口，对R、G、B三个通道分别进行边界填充、邻域提取和中位数计算，最后合并三个通道。

```python
def manual_median_filter_color(image, kernel_size=5):
    pad = kernel_size // 2
    filtered_img = np.zeros_like(image)
    for c in range(3):
        channel = image[:, :, c]
        padded = np.pad(channel, pad_width=pad, mode="edge")
        for i in range(channel.shape[0]):
            for j in range(channel.shape[1]):
                region = padded[i:i+kernel_size, j:j+kernel_size]
                filtered_img[i, j, c] = np.median(region)
    return filtered_img
```

![图4 椒盐噪声与手动彩色中值滤波结果](./截图/04_手动中值滤波.png)

图4 椒盐噪声与手动彩色中值滤波结果

手动结果与OpenCV中值滤波的像素MSE为0.000000，说明相同窗口、边界和逐通道设置下两种实现一致。

### 5 实验结果与量化记录

下表记录各滤波输出与干净RGB图像的像素MSE，作为辅助比较；最终判断仍结合图像观察和噪声模型。

| 噪声与滤波 | MSE记录 |
| --- | --- |
| 椒盐+均值 | 45781.1484 |
| 椒盐+中值 | 136.7387 |
| 椒盐+高斯 | 2713.3379 |
| 高斯+均值 | 45706.6719 |
| 高斯+中值 | 956.5803 |
| 高斯+高斯 | 949.5228 |

完整运行日志、metrics.json和四幅分析图均已保存。图像来源为从参考PDF提取的猫咪图像，程序不依赖未提供的本地p1.jpg。

## 三 实验总结

本次完成了图像读取、BGR到RGB转换、灰度转换、椒盐噪声和高斯噪声添加，以及均值、中值、高斯三种滤波。中值滤波对椒盐噪声更有效，均值或高斯滤波适合平滑连续的高斯噪声。

手动彩色中值滤波按三个通道独立计算，与OpenCV中值滤波保持一致。实验说明滤波选择应结合噪声类型、核大小、数据类型和边缘保留需求。
