# 训练动态追踪清单

## 实验设置

至少跑 2 条线,其他超参完全一致:

1. **Baseline**: vanilla sampled-token log 比 reward
2. **Ours**: 概率差 reward

可选第三条: clipped log 比(REOPOLD 方案)

## 训练时追踪的动态

### 1. 训练侧指标(每步,在 train batch 上算)

| 指标 | 看什么 |
|------|--------|
| **Gradient norm** | 稳定性核心信号——有没有 spike,整体水平比 baseline 大还是小 |
| **Training loss** | 收敛趋势,有没有发散 |
| **Policy entropy** | 会不会熵崩塌(快速下降到接近 0) |
| **Reward 分布**(均值、std、min、max、p05、p95) | 实时验证 stage 1 的静态观察是否在训练中保持 |
| **学生概率均值**(采样到的 token 上) | 看学生是不是过度自信(均值 -> 1) |

### 2. 验证侧指标(在 held-out 上算,每 N 步评一次)

| 指标 | 在哪里算 | 看什么 |
|------|---------|--------|
| **Validation loss / reward** | held-out prompts 上跑 forward | 泛化情况 |
| **Benchmark accuracy** | held-out benchmark(如 GSM8K/MATH 子集) | 实际下游性能,样本效率 |

**评估频率**: 每 20-50 步一次(跑通 pipeline 时频率高,稳定后可以降低)。

## 哪些在 train,哪些在 held-out

- **训练动态**(gradient norm、loss、entropy、reward 分布): **train batch** 上算,实时 log
- **泛化和性能**(benchmark accuracy、val loss): **held-out** 上算,定期评

**重点提醒**: reward 分布的统计只在 train 上看。

## 关键对比图

每张图都把所有方法叠在一起对比:

1. **Gradient norm vs step**(对数 y 轴)
2. **Policy entropy vs step**
3. **Validation accuracy vs step**
4. **Training reward 分布演化**(每 50 步一个直方图)

## 三个最关键的判断点

1. 概率差比 vanilla log-ratio 的 gradient norm 小吗?
2. 概率差的 validation accuracy 比 vanilla log-ratio 高吗?
3. 两者熵下降的速度一样吗?

