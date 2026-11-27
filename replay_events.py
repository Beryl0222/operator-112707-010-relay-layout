"""按交换记录重放事件并输出报告，演示进程交换链路如何调用引擎。

用法：
    python3 replay_events.py [samples/request.json] [--json]

只读取合成资料，不会修改交换文件：缓冲在内存副本上重放。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from exchange_engine import (ExchangeEngine, ViewSpec, TransferSpec,
                             tiled_transpose_bytes)


def load_case(path):
    """读取交换记录，返回配置与缓冲的可写内存副本。"""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = Path(path).parent
    buffer = np.array(np.load(samples / "buffer.npy", mmap_mode="r"),
                      dtype=np.uint8)
    return cfg, samples, buffer


def build_specs(cfg):
    views = {n: ViewSpec(tuple(v["shape"]), v["base"], tuple(v["strides"]),
                         v["dtype"])
             for n, v in cfg["views"].items()}
    transfers = [TransferSpec(views[t["view"]], t["layout"], tuple(t["order"]),
                              tuple(t["tile"]), t["base"], t["pad"],
                              tuple(tuple(x) for x in t["allow"]))
                 for t in cfg["transfers"]]
    return views, transfers


def replay_events(cfg, buffer):
    """逐条重放事件，返回 (引擎, 每条事件的结果列表)。"""
    eng = ExchangeEngine(buffer, cfg["budget"])
    for name, spec in cfg["layouts"].items():
        eng.register_layout(name, spec)
    views, transfers = build_specs(cfg)
    results = []
    for ev in cfg["events"]:
        op = ev["op"]
        if op == "borrow":
            r = eng.borrow(ev["layout"], ev["tile"], ev["id"])
        elif op == "release":
            r = eng.release(ev["id"])
        elif op == "exchange":
            r = eng.exchange(ev["group"],
                             [transfers[k] for k in ev["transfers"]])
        elif op == "inverse":
            r = eng.inverse(ev["layout"], views[ev["view"]],
                            allow=[tuple(x) for x in ev["allow"]])
        else:
            raise ValueError(f"未知操作：{op}")
        results.append((ev, r))
    return eng, results


def describe(ev, r):
    op = ev["op"]
    if op == "borrow":
        if r.ok:
            d = r.data
            return (f"borrow {ev['id']} {ev['layout']}#{ev['tile']} → ok "
                    f"有效 {d.valid_shape} 字节 {d.byte_range}")
        return f"borrow {ev['id']} {ev['layout']}#{ev['tile']} → {r.status} {r.message}"
    if op == "release":
        return f"release {ev['id']} → {r['status']}"
    if op == "exchange":
        extra = ""
        if r.status == "completed":
            m = r.metrics
            extra = (f" 布局 {sorted(r.layouts)} 暂存峰值 {m['peak_staging']}"
                     f"/{m['budget']} 循环 {m['cycles']}")
            if r.cached:
                extra = " 布局 " + str(sorted(r.layouts)) + "（重送查询，未搬运）"
        elif r.conflicts:
            extra = f" 冲突区间 {r.conflicts} 受影响 {r.affected_tiles}"
        return f"exchange {ev['group']} → {r.status}{extra}"
    if op == "inverse":
        extra = ""
        if r.ok:
            extra = f" 写回 {r.written} 元素"
        elif r.conflicts:
            extra = f" 冲突区间 {r.conflicts} 受影响 {r.affected_tiles}"
        return f"inverse {ev['layout']} → {r.status}{extra}"
    return op


def view_matrix(buffer, view):
    """按逻辑元素映射读出视图矩阵（支持未对齐的字节位置）。"""
    es = np.dtype(view.dtype).itemsize
    b = view.element_bytes().ravel()
    raw = buffer[b[:, None] + np.arange(es)].copy()
    return raw.view(view.dtype).reshape(view.shape)


def verify_replay(eng, buffer, original, cfg):
    """独立复核重放结果：逻辑元素映射、原值语义与空隙保持。"""
    views, _ = build_specs(cfg)
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    # 交换集合按同一时刻的原值解释：与原始缓冲的逻辑映射 bitwise 比较
    for view_name, layout_name in (("A", "to_right"), ("B", "to_left"),
                                   ("C", "other")):
        h = eng.layouts.get(layout_name)
        if h is None:
            check(f"布局 {layout_name} 发布", False, "未发布")
            continue
        spec = next(t for t in cfg["transfers"] if t["layout"] == layout_name)
        m = view_matrix(original, views[view_name])
        expect = tiled_transpose_bytes(m, tuple(spec["tile"]), spec["pad"],
                                       tuple(spec["order"]))
        s, e = h.byte_range
        check(f"布局 {layout_name} 内容", bytes(buffer[s:e]) == expect)

    # 尾块有效范围：尺寸不整除 tile 时下游凭有效范围消费
    h = eng.layouts["to_right"]
    check("to_right 尾块有效范围", h.tile_valid(2) == (1, 3),
          str(h.tile_valid(2)))

    # 逆向重排：restore 视图得到 A 的原值
    restore = view_matrix(buffer, views["restore"])
    expect_a = view_matrix(original, views["A"])
    check("逆向写回原值", np.array_equal(restore, expect_a))

    # 步长空隙与未授权区域不被覆盖
    check("步长空隙 [175,181) 保持",
          bytes(buffer[175:181]) == bytes(original[175:181]))
    check("未授权空隙 [191,197) 保持",
          bytes(buffer[191:197]) == bytes(original[191:197]))

    # 原布局身份：被覆盖的失效，未覆盖的继续有效
    check("old_left 已失效", eng.layouts["old_left"].superseded)
    check("old_right 已失效", eng.layouts["old_right"].superseded)
    check("old_gap 继续有效", not eng.layouts["old_gap"].superseded)
    return checks


def run_scale(cfg, samples):
    """规模交换：两个源区合用同一缓冲，在预算内完成换位并 bitwise 校验。"""
    sc = cfg["scale"]
    buffer = np.array(np.load(samples / "scale_buffer.npy", mmap_mode="r"),
                      dtype=np.uint8)
    shape = tuple(sc["input_shape"])
    tile = tuple(sc["tiles"])
    dt = sc["dtype"]
    es = np.dtype(dt).itemsize
    nbytes = int(np.prod(shape)) * es
    o0, o1 = (int(x) for x in sc["swap_offsets"])
    m0 = buffer[o0:o0 + nbytes].view(dt).reshape(shape).copy()
    m1 = buffer[o1:o1 + nbytes].view(dt).reshape(shape).copy()
    free_before = buffer[o1 + nbytes:].copy()

    eng = ExchangeEngine(buffer, sc["budget"])
    strides = tuple(sc["strides"])
    t0 = TransferSpec(ViewSpec(shape, o0, strides, dt), "scale_at_right",
                      (1, 0), tile, o1, 0, ((o1, o1 + nbytes),))
    t1 = TransferSpec(ViewSpec(shape, o1, strides, dt), "scale_at_left",
                      (1, 0), tile, o0, 0, ((o0, o0 + nbytes),))
    start = time.perf_counter()
    res = eng.exchange("scale_swap", [t0, t1])
    elapsed = time.perf_counter() - start

    checks = [("规模交换完成", res.ok, res.message)]
    # 字节比较要求 bitwise 等于逻辑元素映射
    checks.append(("右区 = 左区原值的转置分块",
                   bytes(buffer[o1:o1 + nbytes]) ==
                   tiled_transpose_bytes(m0, tile), ""))
    checks.append(("左区 = 右区原值的转置分块",
                   bytes(buffer[o0:o0 + nbytes]) ==
                   tiled_transpose_bytes(m1, tile), ""))
    checks.append(("空闲区保持",
                   bytes(buffer[o1 + nbytes:]) == bytes(free_before), ""))
    peak = res.metrics.get("peak_staging", -1)
    checks.append((f"暂存峰值 {peak} ≤ 预算 {sc['budget']}",
                   0 <= peak <= sc["budget"], ""))
    return res, elapsed, checks


def main(argv):
    path = argv[1] if len(argv) > 1 and not argv[1].startswith("-") \
        else "samples/request.json"
    as_json = "--json" in argv
    cfg, samples, buffer = load_case(path)
    original = buffer.copy()
    eng, results = replay_events(cfg, buffer)
    lines = [f"[{i}] {describe(ev, r)}" for i, (ev, r) in enumerate(results, 1)]
    checks = verify_replay(eng, buffer, original, cfg)
    scale_res, scale_elapsed, scale_checks = run_scale(cfg, samples)
    all_checks = checks + scale_checks
    report = {
        "events": [{"op": ev["op"],
                    "status": r["status"] if isinstance(r, dict) else r.status,
                    "conflicts": getattr(r, "conflicts", []),
                    "message": getattr(r, "message", "")}
                   for ev, r in results],
        "checks": [{"name": n, "ok": ok, "detail": d}
                   for n, ok, d in all_checks],
        "scale_metrics": dict(scale_res.metrics, elapsed_s=round(scale_elapsed, 3)),
    }
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print("== 事件重放 ==")
        print("\n".join(lines))
        print("== 复核 ==")
        for n, ok, d in all_checks:
            print(f"{'PASS' if ok else 'FAIL'} {n} {d}")
        m = scale_res.metrics
        print(f"== 规模交换 == 元素 {m.get('moved_elements')} "
              f"循环 {len(m.get('cycles', []))} 个 "
              f"暂存峰值 {m.get('peak_staging')}/{m.get('budget')} 字节 "
              f"耗时 {scale_elapsed:.2f}s")
    return 0 if all(ok for _, ok, _ in all_checks) and scale_res.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
