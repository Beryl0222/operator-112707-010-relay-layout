"""张量交换引擎：转置分块、逆向重排与受限暂存的缓冲交换。

实现 exchange.md 记载的约定：

* 视图按字节地址描述（shape/base/strides/dtype）；strides 为字节距离，
  允许负步长与零步长广播读；合法输入范围按逐元素实际触碰的字节计算，
  可与其他视图共享。
* 正向交换按 transpose order 把视图重排为行列瓦片顺序的连续布局，瓦片
  内部行优先；尾块按转置后真实形状裁切，填充位写登记的同类型 pad，
  填充不归入业务元素。
* 交换集合按同一时刻的原值解释，不使用集合内已写的数据；集合成功时
  才一起发布布局身份；完整成功的批重送只查询原布局信息，不重新搬运。
* 借用钉住整个 tile 的实际字节（有效值与填充），写入是否可行按真正
  触碰的字节判定；授权按半开字节区间记录。
* 容量计任何源字节的副本及用于变换的暂存数组；已分配的源/目标区域与
  索引、借用记录等簿记元数据不计。

正向交换要求源字节按元素宽度对齐（资料中的视图均满足）；逆向重排按
字节级调度，支持未按元素宽度对齐的写回视图。引擎为单线程嵌入式设计，
replay_events.py 演示了进程交换链路如何通过 JSON 记录驱动它。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# 搬运只关心字节宽度，按位移动，不改变数值表示
_MOVE_DTYPE = {1: "u1", 2: "<i2", 4: "<i4", 8: "<i8"}


# ------------------------------------------------------------------
# 半开字节区间工具

def merge_intervals(intervals):
    """合并半开区间列表，返回排序后的元组列表。"""
    ivs = sorted((int(s), int(e)) for s, e in intervals if e > s)
    out = []
    for s, e in ivs:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def intersect_intervals(a, b):
    """两组半开区间的交集。"""
    out = []
    for s1, e1 in a:
        for s2, e2 in b:
            s, e = max(s1, s2), min(e1, e2)
            if s < e:
                out.append((s, e))
    return merge_intervals(out)


def uncovered_part(start, end, allow):
    """返回 [start, end) 未被授权区间并集覆盖的部分。"""
    cur = int(start)
    end = int(end)
    bad = []
    for s, e in merge_intervals(allow):
        if e <= cur:
            continue
        if s >= end:
            break
        if s > cur:
            bad.append((cur, min(s, end)))
        cur = max(cur, e)
        if cur >= end:
            break
    if cur < end:
        bad.append((cur, end))
    return bad


# ------------------------------------------------------------------
# 视图、布局与传输描述

@dataclass(frozen=True)
class ViewSpec:
    """普通视图：shape/base/strides/dtype，strides 为字节距离，可负可零。"""

    shape: tuple
    base: int
    strides: tuple
    dtype: str

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(int(x) for x in self.shape))
        object.__setattr__(self, "strides", tuple(int(x) for x in self.strides))
        object.__setattr__(self, "base", int(self.base))
        np.dtype(self.dtype)  # 校验类型可解析

    @property
    def esize(self):
        return np.dtype(self.dtype).itemsize

    def element_bytes(self):
        """每个逻辑元素的起始字节（与 shape 同形的有符号数组）。"""
        i0 = np.arange(self.shape[0], dtype=np.int64).reshape(-1, 1)
        i1 = np.arange(self.shape[1], dtype=np.int64).reshape(1, -1)
        return self.base + i0 * self.strides[0] + i1 * self.strides[1]

    def touched_intervals(self):
        """逐元素实际触碰的半开字节区间（合并后），可与其他视图共享。"""
        e = self.esize
        n1 = self.shape[1]
        step = self.strides[1]
        ivs = []
        for i in range(self.shape[0]):
            a = self.base + i * self.strides[0]
            if abs(step) <= e:
                lo = a + min(0, (n1 - 1) * step)
                ivs.append((lo, a + max(0, (n1 - 1) * step) + e))
            else:  # 行内有空隙，逐元素记录
                for j in range(n1):
                    ivs.append((a + j * step, a + j * step + e))
        return merge_intervals(ivs)


@dataclass
class TileData:
    """一次借用读到的整个 tile：有效值与填充。"""

    layout: str
    index: int
    byte_range: tuple
    valid_shape: tuple
    values: np.ndarray
    padding: dict
    raw: bytes


@dataclass
class LayoutHandle:
    """已交接的布局身份：后续算子凭它直接读布局与有效范围。"""

    name: str
    base: int
    logical_shape: tuple  # 存储的逻辑形状（转置后）
    tile: tuple
    dtype: str
    pad: int
    order: tuple = ()      # 产生它的 transpose order，逆向重排要用
    source_shape: tuple = ()  # 转置前形状
    superseded: bool = False  # 字节区域被后续交换覆盖后置真

    @property
    def esize(self):
        return np.dtype(self.dtype).itemsize

    @property
    def grid(self):
        return (-(-self.logical_shape[0] // self.tile[0]),
                -(-self.logical_shape[1] // self.tile[1]))

    @property
    def tile_count(self):
        g0, g1 = self.grid
        return g0 * g1

    @property
    def tile_bytes(self):
        return self.tile[0] * self.tile[1] * self.esize

    @property
    def byte_range(self):
        return (self.base, self.base + self.tile_count * self.tile_bytes)

    def tile_byte_range(self, index):
        """瓦片按行列顺序编号后的半开字节区间。"""
        if not 0 <= int(index) < self.tile_count:
            raise IndexError(f"瓦片索引越界：{index}")
        s = self.base + int(index) * self.tile_bytes
        return (s, s + self.tile_bytes)

    def tile_valid(self, index):
        """尾块按真实形状裁切后的有效行列数，下游凭它消费尾块。"""
        g0, g1 = self.grid
        tr, tc = divmod(int(index), g1)
        vr = min(self.tile[0], self.logical_shape[0] - tr * self.tile[0])
        vc = min(self.tile[1], self.logical_shape[1] - tc * self.tile[1])
        return (vr, vc)

    def read_tile(self, buffer, index):
        """读取整个 tile 的有效值和填充（借用语义）。"""
        t0, t1 = self.tile
        s, e = self.tile_byte_range(index)
        raw = bytes(buffer[s:e])
        arr = np.frombuffer(raw, dtype=self.dtype).reshape(t0, t1)
        vr, vc = self.tile_valid(index)
        padding = {}
        for r in range(t0):
            for c in range(t1):
                if r >= vr or c >= vc:
                    padding[(r, c)] = int(arr[r, c])
        return TileData(layout=self.name, index=int(index), byte_range=(s, e),
                        valid_shape=(vr, vc), values=arr[:vr, :vc].copy(),
                        padding=padding, raw=raw)


@dataclass(frozen=True)
class TransferSpec:
    """一笔交换：视图按 order 转置分块写入 base 起的连续目标域。"""

    view: ViewSpec
    layout: str
    order: tuple
    tile: tuple
    base: int
    pad: int
    allow: tuple  # 半开字节区间列表

    def fingerprint(self):
        return (self.view.shape, self.view.base, self.view.strides, self.view.dtype,
                self.layout, tuple(self.order), tuple(self.tile), self.base,
                self.pad, tuple(tuple(x) for x in self.allow))


# ------------------------------------------------------------------
# 结果类型

@dataclass
class ExchangeResult:
    status: str = ""          # completed / deferred / rejected
    group: str = ""
    cached: bool = False      # 完整成功的重送：只查询不搬运
    layouts: dict = field(default_factory=dict)
    conflicts: list = field(default_factory=list)   # 冲突区间（半开）
    blocking_borrows: list = field(default_factory=list)
    affected_tiles: list = field(default_factory=list)  # (layout, tile)
    usable_layouts: list = field(default_factory=list)  # 仍可使用的视图
    message: str = ""
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == "completed"


@dataclass
class InverseResult:
    status: str = ""          # completed / conflict / unavailable
    layout: str = ""
    written: int = 0          # 写回的真实元素数
    conflicts: list = field(default_factory=list)
    blocking_borrows: list = field(default_factory=list)
    affected_tiles: list = field(default_factory=list)
    usable_layouts: list = field(default_factory=list)  # 仍可使用的视图
    message: str = ""
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == "completed"


@dataclass
class BorrowResult:
    status: str = ""          # ok / error
    layout: str = ""
    tile_index: int = -1
    interval: tuple = ()
    data: TileData = None
    message: str = ""

    @property
    def ok(self):
        return self.status == "ok"


class _Reject(Exception):
    """计划阶段的硬拒绝：携带冲突区间与受影响 tile。"""

    def __init__(self, message, conflicts=None, affected_tiles=None):
        super().__init__(message)
        self.message = message
        self.conflicts = list(conflicts or [])
        self.affected_tiles = list(affected_tiles or [])


# ------------------------------------------------------------------
# 引擎

class ExchangeEngine:
    """在一块工作内存上执行转置分块交换、借用管理与逆向重排。"""

    def __init__(self, buffer, budget):
        if not isinstance(buffer, np.ndarray) or buffer.dtype != np.uint8 \
                or buffer.ndim != 1 or not buffer.flags.writeable:
            raise TypeError("buffer 需为可写的一维 np.uint8 数组")
        self.buffer = buffer
        self.budget = int(budget)
        self.layouts = {}       # name -> LayoutHandle（已发布的布局身份）
        self.borrows = {}       # borrower_id -> 借用记录
        self.version = 0        # 缓冲版本：每次成功写入递增
        self.write_log = []     # (version, 写入区间) 用于原版本核对
        self._pending = {}      # group -> 延后登记（原始源版本）
        self._completed = {}    # group -> 成功登记（幂等重送）
        self._failed = {}       # group -> 拒绝原因

    # ---------------------------------------------------------- 布局登记

    def register_layout(self, name, spec):
        """登记交换前已存在的布局身份（无转置来源信息）。"""
        h = LayoutHandle(name=name, base=int(spec["base"]),
                         logical_shape=tuple(spec["shape"]),
                         tile=tuple(spec["tile"]), dtype=spec["dtype"],
                         pad=int(spec["pad"]), order=(),
                         source_shape=tuple(spec["shape"]))
        self.layouts[name] = h
        return h

    def _usable_layouts(self):
        return [{"layout": n, "byte_range": h.byte_range}
                for n, h in self.layouts.items() if not h.superseded]

    # ---------------------------------------------------------- 借用

    def borrow(self, layout, tile_index, borrower_id):
        """借用已交接布局的一个 tile：读取整个 tile 的有效值和填充。

        借用期间该 tile 的实际字节内容保持；借用前必须完成相关布局交换，
        不可出借中间状态。
        """
        h = self.layouts.get(layout)
        if h is None:
            return BorrowResult("error", layout=layout,
                                message=f"布局 {layout!r} 尚未发布：借用前必须完成"
                                        "相关布局交换，不可出借中间状态")
        if h.superseded:
            return BorrowResult("error", layout=layout,
                                message=f"布局 {layout!r} 的字节区域已被后续交换覆盖，"
                                        "身份失效")
        if not 0 <= int(tile_index) < h.tile_count:
            return BorrowResult("error", layout=layout,
                                message=f"瓦片索引越界：{tile_index}")
        if borrower_id in self.borrows:
            return BorrowResult("error", layout=layout,
                                message=f"读者 {borrower_id!r} 存在未归还的借用")
        for rec in self.borrows.values():
            if rec["layout"] == layout and rec["tile"] == int(tile_index):
                return BorrowResult("error", layout=layout,
                                    message=f"瓦片 {layout}#{tile_index} 已借出")
        interval = h.tile_byte_range(tile_index)
        data = h.read_tile(self.buffer, tile_index)
        self.borrows[borrower_id] = {"layout": layout, "tile": int(tile_index),
                                     "interval": interval}
        return BorrowResult("ok", layout=layout, tile_index=int(tile_index),
                            interval=interval, data=data)

    def release(self, borrower_id):
        """归还借用，释放其钉住的字节区间。"""
        rec = self.borrows.pop(borrower_id, None)
        if rec is None:
            return {"status": "error", "message": f"未知读者 {borrower_id!r}"}
        return {"status": "released", "id": borrower_id,
                "layout": rec["layout"], "tile": rec["tile"]}

    # ---------------------------------------------------------- 正向交换

    def exchange(self, group, transfers):
        """执行一组交换请求；按同一时刻的原值解释整个集合。

        成功时一起发布布局身份；完整成功的重送只查询原布局信息；
        被借用阻塞时延后登记，释放后凭最新借用与原始源版本重算。
        """
        transfers = list(transfers)
        if not transfers:
            return ExchangeResult("rejected", group, message="空交换集合")
        names = [t.layout for t in transfers]
        if len(set(names)) != len(names):
            return ExchangeResult("rejected", group, message="组内布局身份重复")
        fp = tuple(t.fingerprint() for t in transfers)
        if group in self._completed:
            rec = self._completed[group]
            if rec["fingerprint"] != fp:
                return ExchangeResult("rejected", group,
                                      message="批身份与已完成登记不符")
            return ExchangeResult("completed", group, cached=True,
                                  layouts={n: self.layouts[n] for n in rec["layouts"]},
                                  metrics=dict(rec["metrics"]),
                                  message="完整成功的重送：查询原布局信息，不重新搬运")
        if group in self._pending:
            rec = self._pending[group]
            if rec["fingerprint"] != fp:
                return ExchangeResult("rejected", group,
                                      message="批身份与延后登记不符")
            stale = []
            for v, ivs in self.write_log:
                if v > rec["version"]:
                    stale += intersect_intervals(rec["sources"], ivs)
            if stale:
                self._pending.pop(group)
                self._failed[group] = "原版本无法读取"
                return ExchangeResult("rejected", group,
                                      conflicts=merge_intervals(stale),
                                      message="原版本无法读取：源区间已被后续写入覆盖，"
                                              "拒绝并说明")
        try:
            plan = self._plan_group(transfers)
        except _Reject as rj:
            self._pending.pop(group, None)
            self._failed[group] = rj.message
            return ExchangeResult("rejected", group, conflicts=rj.conflicts,
                                  affected_tiles=rj.affected_tiles,
                                  usable_layouts=self._usable_layouts(),
                                  message=rj.message)
        # 借用冲突按真正会触碰的字节判断
        borrowed = [b["interval"] for b in self.borrows.values()]
        hits = intersect_intervals(plan["write_intervals"], borrowed)
        if hits:
            blocking = [bid for bid, b in self.borrows.items()
                        if intersect_intervals([b["interval"]], hits)]
            affected = self._affected_tiles(plan, hits)
            if group not in self._pending:
                self._pending[group] = {"fingerprint": fp,
                                        "sources": plan["source_intervals"],
                                        "version": self.version}
            return ExchangeResult("deferred", group, conflicts=hits,
                                  blocking_borrows=blocking,
                                  affected_tiles=affected,
                                  usable_layouts=self._usable_layouts(),
                                  message="目标写入触碰已借出瓦片，延后等待归还；"
                                          "相关借用和原布局继续有效")
        schedule = self._build_schedule(plan)
        if self.budget < plan["esize"] or \
                (schedule["cycles"] and self.budget < 2 * plan["esize"]):
            self._pending.pop(group, None)
            self._failed[group] = "预算不足"
            return ExchangeResult(
                "rejected", group,
                conflicts=intersect_intervals(plan["write_intervals"],
                                              plan["source_intervals"]),
                usable_layouts=self._usable_layouts(),
                message="预算不足：受限暂存内不存在合法换位方案；"
                        "相关借用和原布局继续有效")
        metrics = self._execute(plan, schedule)
        return self._publish(group, transfers, plan, metrics, fp)

    def _publish(self, group, transfers, plan, metrics, fp):
        handles = {}
        for t, info in zip(transfers, plan["per_transfer"]):
            h = LayoutHandle(name=t.layout, base=t.base,
                             logical_shape=info["out_shape"], tile=tuple(t.tile),
                             dtype=t.view.dtype, pad=t.pad, order=tuple(t.order),
                             source_shape=t.view.shape)
            self.layouts[t.layout] = h
            handles[t.layout] = h
        written = merge_intervals(plan["write_intervals"])
        for name, old in self.layouts.items():
            if name not in handles and not old.superseded and \
                    intersect_intervals([old.byte_range], written):
                old.superseded = True
        self.version += 1
        self.write_log.append((self.version, written))
        self._completed[group] = {"fingerprint": fp, "layouts": list(handles),
                                  "metrics": metrics}
        self._pending.pop(group, None)
        return ExchangeResult("completed", group, layouts=handles, metrics=metrics)

    # ---------------------------------------------------------- 逆向重排

    def inverse(self, layout, view, allow):
        """把已交接布局按来源 order 逆置换回目标视图。

        只写真实元素（填充位只读、不归入业务元素），遵守目标视图的步长
        及授权字节；按字节级调度，支持未对齐视图。
        """
        usable = self._usable_layouts()
        h = self.layouts.get(layout)
        if h is None or h.superseded:
            return InverseResult("unavailable", layout=layout,
                                 usable_layouts=usable,
                                 message="布局未发布或字节已被覆盖，逆向重排不可用")
        if not h.order or len(h.order) != 2:
            return InverseResult("unavailable", layout=layout,
                                 usable_layouts=usable,
                                 message="布局缺少转置来源信息，无法逆向")
        if tuple(view.shape) != tuple(h.source_shape):
            return InverseResult("unavailable", layout=layout,
                                 usable_layouts=usable,
                                 message=f"目标视图形状 {tuple(view.shape)} 与布局源"
                                         f"形状 {h.source_shape} 不符")
        esize = h.esize
        if view.esize != esize:
            return InverseResult("unavailable", layout=layout,
                                 usable_layouts=usable,
                                 message="目标视图元素宽度与布局不一致")
        allow = [tuple(x) for x in allow]
        dest_elem = view.element_bytes().ravel()  # 每个真实元素的起始字节
        if dest_elem.size:
            if dest_elem.min() < 0 or \
                    dest_elem.max() + esize > self.buffer.size:
                return InverseResult("unavailable", layout=layout,
                                     usable_layouts=usable,
                                     message="目标视图字节范围越出缓冲")
        # 布局逻辑元素槽位：out_idx[m] = in_idx[order[m]]
        t0, t1 = h.tile
        g1 = h.grid[1]
        i0 = np.arange(view.shape[0], dtype=np.int64).reshape(-1, 1)
        i1 = np.arange(view.shape[1], dtype=np.int64).reshape(1, -1)
        in_idx = [i0, i1]
        o0 = in_idx[h.order[0]]
        o1 = in_idx[h.order[1]]
        src_slot = h.base // esize + ((o0 // t0) * g1 + (o1 // t1)) * (t0 * t1) \
            + (o0 % t0) * t1 + (o1 % t1)
        src_slot = src_slot.ravel()
        # 字节级展开：支持未对齐的写回视图
        offs = np.arange(esize, dtype=np.int64)
        dest_bytes = (dest_elem.reshape(-1, 1) + offs).ravel()
        src_bytes = (src_slot.reshape(-1, 1) * esize + offs).ravel()
        elem_of_byte = np.repeat(np.arange(dest_elem.size), esize)
        # 两个可写逻辑元素不得占同一位置
        if np.unique(dest_bytes).size != dest_bytes.size:
            srt = np.sort(dest_bytes)
            dup = np.unique(srt[1:][srt[1:] == srt[:-1]])
            conflicts = [(int(b), int(b) + 1) for b in dup[:16]]
            return InverseResult("unavailable", layout=layout,
                                 conflicts=conflicts, usable_layouts=usable,
                                 message="两个可写逻辑元素占同一位置"
                                         "（目标视图步长发生重叠）")
        # 授权按半开字节区间记录
        bad = []
        for b in np.unique(dest_bytes):
            bad += uncovered_part(int(b), int(b) + 1, allow)
        if bad:
            bad = merge_intervals(bad)
            return InverseResult("conflict", layout=layout, conflicts=bad,
                                 affected_tiles=self._inverse_affected(
                                     h, dest_bytes, elem_of_byte, src_slot, bad),
                                 usable_layouts=usable,
                                 message="声明范围冲突：写回目标超出授权区间")
        # 借用冲突按真正会触碰的字节判断
        write_ivs = merge_intervals([(int(b), int(b) + 1) for b in dest_bytes])
        borrowed = [b["interval"] for b in self.borrows.values()]
        hits = intersect_intervals(write_ivs, borrowed)
        if hits:
            blocking = [bid for bid, b in self.borrows.items()
                        if intersect_intervals([b["interval"]], hits)]
            return InverseResult("conflict", layout=layout, conflicts=hits,
                                 blocking_borrows=blocking,
                                 affected_tiles=self._inverse_affected(
                                     h, dest_bytes, elem_of_byte, src_slot, hits),
                                 usable_layouts=usable,
                                 message="写回触碰已借出瓦片；相关借用和原布局继续有效")
        plan = {"esize": 1, "dests": dest_bytes, "srcs": src_bytes,
                "pad_dests": np.empty(0, np.int64),
                "pad_vals": np.empty(0, np.int64)}
        schedule = self._build_schedule(plan)
        if schedule["cycles"] and self.budget < 2:
            return InverseResult("unavailable", layout=layout,
                                 usable_layouts=usable,
                                 message="预算不足：无法暂存完成逆向换位")
        metrics = self._execute(plan, schedule)
        written = merge_intervals(write_ivs)
        for name, old in self.layouts.items():
            if not old.superseded and intersect_intervals([old.byte_range], written):
                old.superseded = True
        self.version += 1
        self.write_log.append((self.version, written))
        return InverseResult("completed", layout=layout,
                             written=int(dest_elem.size), metrics=metrics)

    def _inverse_affected(self, h, dest_bytes, elem_of_byte, src_slot, bad):
        """定位写回失败波及的布局 tile。"""
        badset = set()
        for s, e in bad:
            badset.update(range(s, e))
        tiles = set()
        g1 = h.grid[1]
        t0, t1 = h.tile
        for pos, b in enumerate(dest_bytes):
            if int(b) in badset:
                slot = int(src_slot[elem_of_byte[pos]])
                rel = slot - h.base // h.esize
                lin = rel // (t0 * t1)
                tiles.add((h.name, int(lin)))
        return sorted(tiles)

    # ---------------------------------------------------------- 计划

    def _plan_group(self, transfers):
        """生成整组的元素槽级写计划；不做任何写入。"""
        esizes = {t.view.esize for t in transfers}
        if len(esizes) != 1:
            raise _Reject("同组交换暂不支持混合元素宽度")
        esize = esizes.pop()
        if self.buffer.size % esize:
            raise _Reject("缓冲长度与元素宽度不对齐")
        nslots = self.buffer.size // esize
        dest_seen = np.zeros(nslots, dtype=bool)
        all_dests, all_srcs, all_pads, all_padvals = [], [], [], []
        per_transfer, write_intervals, source_intervals = [], [], []
        for t in transfers:
            view = t.view
            o_shape = (view.shape[t.order[0]], view.shape[t.order[1]])
            t0, t1 = t.tile
            g0 = -(-o_shape[0] // t0)
            g1 = -(-o_shape[1] // t1)
            total = g0 * g1 * t0 * t1 * esize
            if t.base < 0 or t.base + total > self.buffer.size or t.base % esize:
                raise _Reject(f"布局 {t.layout!r} 目标字节域越出缓冲或未对齐")
            info = np.iinfo(view.dtype)
            if not info.min <= t.pad <= info.max:
                raise _Reject(f"布局 {t.layout!r} 填充值超出 {view.dtype} 表示范围")
            # 授权按半开字节区间记录
            bad = uncovered_part(t.base, t.base + total, t.allow)
            if bad:
                affected = [(t.layout, k) for k in range(g0 * g1)
                            if intersect_intervals(
                                [(t.base + k * t0 * t1 * esize,
                                  t.base + (k + 1) * t0 * t1 * esize)], bad)]
                raise _Reject("声明范围冲突：目标布局字节超出授权区间",
                              conflicts=bad, affected_tiles=affected)
            dests, srcs = self._forward_arrays(view, t.order, t.tile, t.base,
                                               esize, o_shape)
            pads = self._pad_slots(o_shape, t.tile, t.base, esize)
            for arr in (dests, pads):
                if arr.size == 0:
                    continue
                uniq = np.unique(arr)
                if uniq.size != arr.size or dest_seen[arr].any():
                    # 两个可写逻辑元素占了同一位置
                    dup = uniq if uniq.size != arr.size else \
                        np.unique(arr[dest_seen[arr]])
                    conflicts = [(int(s) * esize, int(s) * esize + esize)
                                 for s in dup[:16]]
                    raise _Reject("两个可写逻辑元素占同一位置",
                                  conflicts=conflicts)
                dest_seen[arr] = True
            all_dests.append(dests)
            all_srcs.append(srcs)
            all_pads.append(pads)
            all_padvals.append(np.full(pads.size, t.pad, dtype=np.int64))
            write_intervals.append((t.base, t.base + total))
            source_intervals.extend(view.touched_intervals())
            per_transfer.append({"layout": t.layout, "out_shape": o_shape,
                                 "grid": (g0, g1), "tile_bytes": t0 * t1 * esize,
                                 "base": t.base, "tile_count": g0 * g1})
        cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, np.int64)
        return {"esize": esize, "dests": cat(all_dests), "srcs": cat(all_srcs),
                "pad_dests": cat(all_pads), "pad_vals": cat(all_padvals),
                "write_intervals": write_intervals,
                "source_intervals": merge_intervals(source_intervals),
                "per_transfer": per_transfer}

    def _forward_arrays(self, view, order, tile, base, esize, o_shape):
        """正向映射：目标槽位 ← 源槽位（向量化，逐元素用到的字节）。"""
        t0, t1 = tile
        g1 = -(-o_shape[1] // t1)
        o0 = np.arange(o_shape[0], dtype=np.int64).reshape(-1, 1)
        o1 = np.arange(o_shape[1], dtype=np.int64).reshape(1, -1)
        tile_lin = (o0 // t0) * g1 + (o1 // t1)
        dest = base // esize + tile_lin * (t0 * t1) + (o0 % t0) * t1 + (o1 % t1)
        in_idx = [None, None]
        in_idx[order[0]] = o0
        in_idx[order[1]] = o1
        src_byte = view.base + in_idx[0] * view.strides[0] \
            + in_idx[1] * view.strides[1]
        if src_byte.size:
            if src_byte.min() < 0 or src_byte.max() + esize > self.buffer.size:
                raise _Reject(f"视图源字节范围越出缓冲：{view!r}")
            if (src_byte % esize).any():
                raise _Reject("源字节位置与元素宽度不对齐")
        return dest.ravel(), (src_byte // esize).ravel()

    @staticmethod
    def _pad_slots(o_shape, tile, base, esize):
        """尾块填充位的槽位（有效区域之外、瓦片之内）。"""
        t0, t1 = tile
        g0 = -(-o_shape[0] // t0)
        g1 = -(-o_shape[1] // t1)
        out = []
        for tr in range(g0):
            vr = min(t0, o_shape[0] - tr * t0)
            for tc in range(g1):
                vc = min(t1, o_shape[1] - tc * t1)
                if vr == t0 and vc == t1:
                    continue
                lin = tr * g1 + tc
                slot0 = base // esize + lin * (t0 * t1)
                for r in range(vr, t0):
                    out.extend(slot0 + r * t1 + c for c in range(t1))
                for r in range(vr):
                    out.extend(slot0 + r * t1 + c for c in range(vc, t1))
        return np.asarray(out, dtype=np.int64)

    def _affected_tiles(self, plan, hits):
        """定位与冲突区间相交的目标 tile。"""
        affected = []
        for info in plan["per_transfer"]:
            for k in range(info["tile_count"]):
                s = info["base"] + k * info["tile_bytes"]
                if intersect_intervals([(s, s + info["tile_bytes"])], hits):
                    affected.append((info["layout"], k))
        return affected

    # ---------------------------------------------------------- 调度与执行

    def _build_schedule(self, plan):
        """把写计划编译为波次与换位循环；保证按原值解释。

        目标位置 d 需要源位置 src_of[d] 的原值。无环部分按拓扑波次
        流式搬运（读者先于被读者写）；环上按循环换位，只暂存一个
        元素打断依赖环。
        """
        esize = plan["esize"]
        nslots = self.buffer.size // esize
        dests, srcs = plan["dests"], plan["srcs"]
        pads = plan["pad_dests"]
        src_of = np.full(nslots, -1, dtype=np.int64)
        src_of[dests] = srcs
        is_dest = np.zeros(nslots, dtype=bool)
        is_dest[dests] = True
        is_dest[pads] = True
        is_pad = np.zeros(nslots, dtype=bool)
        is_pad[pads] = True
        pad_val = np.zeros(nslots, dtype=np.int64)
        pad_val[pads] = plan["pad_vals"]
        # 自环：原值已在目标位置，无需搬运
        loop = srcs == dests
        noop = np.zeros(nslots, dtype=bool)
        if loop.any():
            sl = dests[loop]
            src_of[sl] = -1
            noop[sl] = True
        pending = np.zeros(nslots, dtype=np.int64)
        np.add.at(pending, srcs[~loop], 1)  # 每个源位置的未处理读者数
        processed = noop.copy()
        all_d = np.concatenate([dests, pads])
        current = [int(d) for d in all_d if not noop[d] and pending[d] == 0]
        waves = []
        while current:
            waves.append(np.asarray(current, dtype=np.int64))
            nxt = []
            for d in current:
                processed[d] = True
                s = int(src_of[d])
                if s >= 0:
                    pending[s] -= 1
                    if is_dest[s] and not processed[s] and pending[s] == 0:
                        nxt.append(s)
            current = nxt
        # 剩余目标构成纯换位循环（每个位置恰有一个读者与一个源）
        cycles = []
        seen = np.zeros(nslots, dtype=bool)
        for d0 in np.nonzero(is_dest & ~processed)[0]:
            if seen[d0]:
                continue
            path, idx, x = [], {}, int(d0)
            while True:
                if x in idx:
                    cyc = path[idx[x]:]
                    for n in cyc:
                        seen[n] = True
                    cycles.append(np.asarray(cyc, dtype=np.int64))
                    break
                if x < 0 or seen[x]:
                    raise RuntimeError("内部错误：遗留目标未构成换位循环")
                idx[x] = len(path)
                path.append(x)
                x = int(src_of[x])
        return {"waves": waves, "cycles": cycles, "src_of": src_of,
                "is_pad": is_pad, "pad_val": pad_val}

    def _execute(self, plan, schedule):
        """按调度执行；任何时刻源字节副本与暂存数组不超过预算。"""
        esize = plan["esize"]
        typed = self.buffer.view(_MOVE_DTYPE[esize])
        src_of = schedule["src_of"]
        is_pad = schedule["is_pad"]
        pad_val = schedule["pad_val"]
        chunk = max(1, (self.budget - esize) // esize)
        peak = 0
        moved = 0
        for wave in schedule["waves"]:
            real = wave[~is_pad[wave]]
            padw = wave[is_pad[wave]]
            for i in range(0, real.size, chunk):
                d = real[i:i + chunk]
                vals = typed[src_of[d]].copy()  # 源字节副本，计入容量
                peak = max(peak, vals.nbytes)
                typed[d] = vals
                del vals
                moved += d.size
            for i in range(0, padw.size, chunk):
                pp = padw[i:i + chunk]
                pv = pad_val[pp].astype(typed.dtype)  # 变换暂存，计入容量
                peak = max(peak, pv.nbytes)
                typed[pp] = pv
                del pv
        cycle_lens = []
        for cyc in schedule["cycles"]:
            k = cyc.size
            cycle_lens.append(k)
            staged = typed[cyc[0]:cyc[0] + 1].copy()  # 打断依赖环的暂存
            peak = max(peak, esize)
            i = 0
            while i < k - 1:
                m = min(chunk, k - 1 - i)
                vals = typed[cyc[i + 1:i + 1 + m]].copy()
                peak = max(peak, esize + vals.nbytes)
                typed[cyc[i:i + m]] = vals
                del vals
                i += m
            typed[cyc[k - 1]] = staged[0]
            del staged
            moved += k
        if peak > self.budget:
            raise RuntimeError("内部错误：暂存超出预算")
        return {"moved_elements": int(moved),
                "pad_elements": int(plan["pad_dests"].size),
                "waves": len(schedule["waves"]), "cycles": cycle_lens,
                "peak_staging": int(peak), "budget": self.budget,
                "written_bytes": int(sum(e - s for s, e in merge_intervals(
                    [(int(d) * esize, int(d) * esize + esize)
                     for d in np.concatenate([plan["dests"],
                                              plan["pad_dests"]])])))}


# ------------------------------------------------------------------
# 逻辑元素映射参考（用于 bitwise 校验）

def tiled_transpose_bytes(matrix, tile, pad=0, order=(1, 0)):
    """矩阵按 order 重排后的分块布局字节：行列瓦片顺序、瓦片内行优先、

    尾块按真实形状裁切并以 pad 填充。字节比较要求与该逻辑元素映射
    bitwise 相等。
    """
    m = np.asarray(matrix)
    if order == (1, 0):
        logical = m.T
    elif order == (0, 1):
        logical = m
    else:
        raise ValueError(f"不支持的 order：{order}")
    t0, t1 = tile
    o0, o1 = logical.shape
    g0 = -(-o0 // t0)
    g1 = -(-o1 // t1)
    canvas = np.full((g0 * t0, g1 * t1), pad, dtype=m.dtype)
    canvas[:o0, :o1] = logical
    tiles = canvas.reshape(g0, t0, g1, t1).transpose(0, 2, 1, 3)
    return tiles.tobytes()
