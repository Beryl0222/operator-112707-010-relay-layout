# 张量交换缓冲及分块布局资料

资料是本地合成数据。交换记录见 `samples/request.json`。同名张量存为独立的 NumPy 文件，允许在有限工作区内按需内存映射读取。坐标、版本和操作用语见 [交换约定](exchange.md)。

使用 Python 3.11。安装固定版本依赖后，可以列出资料以及执行输入一致性检查。

```sh
python3 -m pip install -r requirements.txt
python3 inspect_materials.py
python3 -m unittest discover -s tests -v
```

资料清单会显示张量形状、类型和字节数。检查只读取合成资料，不会修改交换文件。

## 交换引擎

`exchange_engine.py` 实现可被进程交换链路调用的转置分块与逆向重排能力（纯 Python CPU，numpy）：

- **正向交换** `ExchangeEngine.exchange(group, transfers)`：把带步长视图（允许负步长、零步长广播读、不连续通道）按 transpose order 重排为行列瓦片布局，尾块按真实形状裁切并写登记的 pad。整组按同一时刻的原值解释；源目标前后覆盖时在预算内暂存换位（拓扑波次 + 依赖环轮换），找不到方案则拒绝并给出冲突区间。
- **借用** `borrow / release`：借用已交接布局身份的 tile，读取整个 tile 的有效值和填充；借用期间实际字节保持，写入冲突按真正触碰的字节判断（步长空隙里的借用不误伤）。集合成功时才一起发布布局身份，部分写好的布局不可出借。
- **幂等与续作**：完整成功的批重送只查询原布局信息，不重新搬运；被借用阻塞的批延后登记，释放后按最新借用与原始源版本重算，原版本无法读取时拒绝并说明。
- **逆向重排** `inverse(layout, view, allow)`：把布局按来源 order 写回目标视图，只写真实元素（填充位只读），逐字节遵守授权半开区间，支持未对齐视图；冲突时定位受影响的 tile 及仍可使用的视图。
- **容量**：计任何源字节的副本及变换暂存数组（`metrics["peak_staging"]`），不超预算；搬运按位移动，不通过变换数值表示释放预算。

`replay_events.py` 演示交换链路：重放 `samples/request.json` 的事件流并独立复核，随后在同一缓冲上对两个 512×512 源区做预算 64KiB 的规模换位，结果与逻辑元素映射 bitwise 比较。

```sh
python3 replay_events.py            # 人类可读报告
python3 replay_events.py --json     # 机器可读报告（供进程链路消费）
python3 -m unittest discover -s tests -v
```
