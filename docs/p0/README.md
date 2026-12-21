# P0 优化与 100 颗骨料对照实验

[返回项目首页](../../README.md) · [原版 50000cc](https://github.com/Junrui-Zhang/scalable-3D-particle-synthesis/tree/50000cc81d1d8677582229aecc81cad9aab5b13e) · [P0 代码 8f498c4](https://github.com/Junrui-Zhang/scalable-3D-particle-synthesis/tree/8f498c4b7f34f74c1477f4904adf445050f2dc83)

**100 颗中，局部凹深超过 25% 的颗粒从 56 颗减少到 24 颗，实测有 15 颗。**
同机完整生成 100 颗，CPU 提速 5.34 倍，GPU 提速 3.77 倍。新版仍有局部深坑，
表面偏圆滑。凸度、球度、磨圆度和扁平度的分布与实测的距离有所增加。

## 改动与实验设置

| 环节 | 原版 | P0 |
|---|---|---|
| [球谐变换](../../src/particle_core/harmonics.py) | cosθ 含两端点且等权 | 中点等面积求积，归一化勒让德递推，按方位阶分离计算 |
| [预处理](../../src/particle_core/io.py) | 输入仅对齐长轴，补齐不同长度的点云 | 三主轴对齐，三阶矩定号，仅用有效顶点重采样 |
| [生成](../../src/particle_generation/generator.py) | 11 阶，分段裁剪与缩放 PCA 得分 | 15 阶，按 PCA 方差直接抽样，分块重构并写盘，支持复用模型 |
| [网格](../../src/particle_core/mesh.py) | Fibonacci 三角面朝向混杂 | 统一面片朝外，规则网格合并两极 |
| [建模](../../src/particle_modeling/modeler.py) | 部分路径写死样本数，自动选阶存在未命中情况 | 按实际样本数处理，默认固定阶，自动模式限制上界并支持回退 |

两版读取同一批 100 个实测 OBJ，各生成 100 颗。主对照保留同形的 22.obj 和 23.obj
以复现原版设置，留出验证单独去重。两版均使用 JAX、种子 42、最高分析阶数 15、
28 个主成分、1,002 × 1,000 积分网格和 Fibonacci 输出参数 316。
P0 保留 95.35% 训练方差，仅遇非有限或非正半径时重抽，这批重抽 0 次。
所有生成坐标均为无量纲，尚未恢复物理粒径或检验 DEM 力学响应。

## 三维形态

![实测、原版与 P0 的代表性和极端样本双视图](selected.png)

每颗分别从 45° 与 135° 水平观察，独立等比缩放。渲染时统一了光照法向，网格检查使用各自原始面序。
实测按文件名编号，生成按输出顺序编号。同列颗粒没有一一对应关系。
三组均包含半径极值比最大的样本，分别为实测 63.obj、原版 #61 和 P0 #92。

| 全分辨率指标 | 实测 | 原版 | P0 |
|---|---:|---:|---:|
| 最大 / 最小半径比，中位数 | 3.07 | 3.92 | 2.99 |
| 最大 / 最小半径比，P90 | 4.33 | 8.33 | 4.29 |
| 最大 / 最小半径比，最大值 | 7.60 | 18.70 | 9.23 |
| 局部凹深，中位数 | 9.01% | 25.88% | 15.15% |
| 局部凹深，P90 | 27.97% | 57.81% | 32.65% |
| 局部凹深超过 25% 的颗数 | 15 | 56 | 24 |
| 最大半径方向距任一极点 ≤ 5° 的颗数 | 21 | 52 | 27 |
| 最大半径方向距任一极点 ≤ 10° 的颗数 | 44 | 70 | 45 |

局部凹深取 1 减去最短半径与同方向凸包半径之比，只衡量这一条射线。
实测以顶点均值为原点，生成沿用球谐原点。25% 仅用于统计。
两组生成网格均有 99,856 个顶点和 199,708 个三角面。每颗朝内的面数从 99,854 降至 0，
共享边绕序冲突从 205,436 降至 0。P0 的 100 颗网格均无边界边、非流形边或零面积面。

## 形态分布与验证

![三组样本在八项形态指标上的累积分布](distributions.png)

KS 距离 D 是两条经验累积分布曲线的最大纵向间隔。D 越小，分布越接近实测。
例如，P0 凸度均值更接近实测，但 D 从 0.12 增至 0.19。

| 指标 | 实测均值 | 原版均值 | P0 均值 | 原版 D | P0 D |
|---|---:|---:|---:|---:|---:|
| 凸度 CI | 0.9405 | 0.9398 | 0.9403 | 0.12 | 0.19 |
| 球度 SI | 0.8340 | 0.8432 | 0.8540 | 0.14 | 0.22 |
| 磨圆度 RI_cos | 0.7820 | 0.7788 | 0.8027 | 0.08 | 0.16 |
| 延伸度 EI | 0.7284 | 0.6579 | 0.7112 | 0.30 | 0.18 |
| 扁平度 FI | 0.6717 | 0.6803 | 0.6736 | 0.11 | 0.13 |

[指标代码](../../src/particle_core/metrics.py)使用单位径向向量计算 RI_cos。
带长度量纲的 RI_length 保留在[汇总表](metrics_summary.csv)中，不跨尺度计算 D。
45 个实测网格按原始索引检查有边界边，逐面累加四面体绝对体积得到的相关指标应视作估计值。
三组统一为 4,096 个方向后，八项指标的变化方向相同。

- [参数对照](controls_summary.csv)显示，P0 保持 11 阶时凹深 P90 为 31.68%，
  仅提高生成阶数无法解释全部改善。15 阶下将 K 提至 45，球度 D 降至 0.17，
  凸度 D 却升至 0.41，因此默认保留 K=28。
- [内部留出验证](holdout_summary.csv)去掉 23.obj 后，在 99 个独立几何上重复 5 次五折划分。
  每折重新拟合 PCA，两种策略共享标准正态随机数。以 4,096 个方向评价，各抽样 1,980 次。
  原版 6 次、P0 0 次有无效半径，无效样本单独计数。25 折平均凹深 D 从 0.588 降到 0.309，
  实测训练组与留出组之间为 0.215。仍需独立数据检验泛化能力。

## 计算效率

在 Linux / WSL、i7-12700KF、RTX 3080、JAX 0.11.1 上各启动三个独立进程，
记录从 Python 启动到数组保存并退出的墙钟时间，含读取、预处理、训练、首次编译和生成。
表中为中位数，不计离线统计、渲染与 OBJ 压缩。

| 运行配置 | 100 颗用时 | 三次范围 | 同后端加速比 | 峰值 RSS | JAX 峰值显存 |
|---|---:|---:|---:|---:|---:|
| CPU 原版 11 阶 | 72.63 s | 71.15–73.29 s | 1.00× | 4,379 MiB | — |
| CPU P0 11 阶 | 13.48 s | 13.42–13.54 s | 5.39× | 925 MiB | — |
| CPU P0 15 阶 | 13.60 s | 13.46–13.61 s | 5.34× | 974 MiB | — |
| GPU 原版 11 阶 | 61.25 s | 60.28–61.43 s | 1.00× | 2,822 MiB | 476.3 MiB |
| GPU P0 15 阶 | 16.24 s | 16.18–19.36 s | 3.77× | 1,561 MiB | 132.6 MiB |

[CPU 记录](benchmark.csv)和 [GPU 记录](gpu_benchmark.csv)中的 before、after、equal11
分别表示原版、P0 默认配置和 P0 同阶对照。GPU 模式仍在 CPU 上执行文件解析、重采样、基函数表构造和 PCA。
显存为关闭预分配后 JAX 分配器的峰值在用字节数，不含其他 CUDA 开销。
复用 P0 已训练模型时，CPU 三次用时为 2.22、2.22、2.17 秒，同种子半径与完整运行逐值一致。

## 复跑主对照

在当前仓库根目录运行。按[数据说明](../../README.md#data-availability)准备
`data/generation/1.obj` 至 `100.obj`。下例为 Bash，使用 GNU time 记录墙钟时间与峰值 RSS。
原版种子和主成分数写在实现中。两版使用各自的源码和独立输出目录。

```bash
python -m pip install -e '.[jax]'
git worktree add --detach ../particle-baseline-50000cc 50000cc
base="$(cd ../particle-baseline-50000cc && pwd)"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu JAX_ENABLE_X64=0

run_particle_batch() {
    local src="$1" out="$2"
    shift 2
    PYTHONPATH="$src/src" /usr/bin/time -f 'seconds=%e peak_KiB=%M' \
        python "$src/scripts/generation/basic_usage.py" \
        --input_folder "$PWD/data/generation" --output_folder "$PWD/results/$out" \
        --backend jax --sampling fibonacci --num_generation_particles 100 \
        --resampling_points 1000 --sampling_points 316 --max_degree 15 "$@"
}

run_particle_batch "$base" before
run_particle_batch "$PWD" after --l_generation 15 --n_components 28 --seed 42
run_particle_batch "$PWD" equal11 --l_generation 11 --n_components 28 --seed 42
run_particle_batch "$PWD" cached --model_in results/after/model.npz --seed 42

for variant in before after equal11; do
    python scripts/generation/measure.py \
        "results/$variant/re_coor_fibonacci_sampling" "results/$variant/metrics.csv"
done
python -m unittest discover -s tests -v
```

计时比较时将各生成命令执行三次。使用 CUDA 时需安装匹配的 JAX 构建，
并设置 `JAX_PLATFORMS=cuda` 和 `XLA_PYTHON_CLIENT_PREALLOCATE=false`。
以上命令复跑主对照和生成组的逐颗指标。参数扩展与留出验证的汇总表是独立实验记录。
原始数据、生成网格、模型和压缩包不随本分支提交。
