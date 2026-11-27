"""交换引擎的行为测试：转置分块、借用冲突、幂等重送、逆向重排与预算。"""
import json
import unittest
from pathlib import Path

import numpy as np

from exchange_engine import (ExchangeEngine, ViewSpec, TransferSpec,
                             tiled_transpose_bytes)
from replay_events import load_case, replay_events, build_specs, view_matrix

ROOT = Path(__file__).resolve().parent.parent
REQUEST = ROOT / "samples" / "request.json"


def fresh_case():
    cfg, _, buffer = load_case(REQUEST)
    return cfg, buffer, buffer.copy()


def run_until(cfg, buffer, count):
    """重放前 count 条事件，返回 (引擎, 结果列表)。"""
    cfg2 = dict(cfg, events=cfg["events"][:count])
    return replay_events(cfg2, buffer)


class ForwardLayoutTests(unittest.TestCase):
    """正向转置分块：负步长、零步长广播、尾块填充。"""

    def setUp(self):
        self.cfg, self.buffer, self.original = fresh_case()
        self.views, self.transfers = build_specs(self.cfg)

    def exchange_one(self, index, group="g"):
        eng = ExchangeEngine(self.buffer, self.cfg["budget"])
        return eng, eng.exchange(group, [self.transfers[index]])

    def test_negative_stride_view_tiles_bitwise(self):
        eng, res = self.exchange_one(0)
        self.assertTrue(res.ok, res.message)
        m = view_matrix(self.original, self.views["A"])
        expect = tiled_transpose_bytes(m, (2, 3), -3)
        self.assertEqual(bytes(self.buffer[40:76]), expect)

    def test_zero_stride_broadcast_read(self):
        eng, res = self.exchange_one(2)
        self.assertTrue(res.ok, res.message)
        # 零步长广播读：同一源字节喂多个输出元素
        self.assertEqual(list(self.buffer[112:120]),
                         [83, 83, 84, 84, 85, 85, 86, 86])

    def test_tail_tile_valid_range_and_pad(self):
        eng, res = self.exchange_one(0)
        h = res.layouts["to_right"]
        self.assertEqual(h.tile_valid(2), (1, 3))   # 尾块裁切
        self.assertEqual(h.tile_valid(0), (2, 3))
        # 填充位写登记的同类型 pad，不归入业务元素
        self.assertEqual(bytes(self.buffer[70:76]),
                         np.array([-3] * 3, dtype="<i2").tobytes())
        data = h.read_tile(self.buffer, 2)
        self.assertEqual(data.valid_shape, (1, 3))
        self.assertEqual(set(data.padding.values()), {-3})
        self.assertEqual(data.values.shape, (1, 3))

    def test_layout_identity_exposes_valid_ranges(self):
        eng, res = self.exchange_one(0)
        h = res.layouts["to_right"]
        self.assertEqual(h.logical_shape, (5, 3))
        self.assertEqual(h.grid, (3, 1))
        self.assertEqual(h.source_shape, (3, 5))
        self.assertEqual(h.order, (1, 0))
        self.assertEqual(h.byte_range, (40, 76))


class ReplayEventTests(unittest.TestCase):
    """按交换记录逐条重放的行为。"""

    def setUp(self):
        self.cfg, self.buffer, self.original = fresh_case()

    def test_borrow_blocks_exchange_and_defers(self):
        eng, results = run_until(self.cfg, self.buffer, 2)
        r1, r2 = results
        self.assertTrue(r1[1].ok)
        self.assertEqual(r1[1].data.raw, bytes(self.original[40:52]))
        res = r2[1]
        self.assertEqual(res.status, "deferred")
        self.assertEqual(res.conflicts, [(40, 52)])  # 让调用者看到冲突区间
        self.assertEqual(res.blocking_borrows, ["reader-0"])
        self.assertIn(("to_right", 0), res.affected_tiles)
        # 相关借用和原布局都继续有效，缓冲未被部分写入
        self.assertIn("reader-0", eng.borrows)
        self.assertEqual(bytes(self.buffer), bytes(self.original))
        self.assertFalse(eng.layouts["old_left"].superseded)

    def test_defer_judges_by_touched_bytes_not_bounding_box(self):
        # 借用只钉住 [40,52)，其余目标区域不阻塞 separate 组
        eng, results = run_until(self.cfg, self.buffer, 3)
        self.assertEqual(results[2][1].status, "completed")

    def test_resume_after_release(self):
        eng, results = run_until(self.cfg, self.buffer, 5)
        res = results[4][1]
        self.assertEqual(res.status, "completed")
        self.assertEqual(set(res.layouts), {"to_left", "to_right"})
        self.assertLessEqual(res.metrics["peak_staging"], self.cfg["budget"])

    def test_swap_preserves_original_values(self):
        eng, results = run_until(self.cfg, self.buffer, 5)
        views, _ = build_specs(self.cfg)
        for view_name, layout_name in (("A", "to_right"), ("B", "to_left")):
            m = view_matrix(self.original, views[view_name])
            expect = tiled_transpose_bytes(m, (2, 3), -3)
            h = eng.layouts[layout_name]
            s, e = h.byte_range
            self.assertEqual(bytes(self.buffer[s:e]), expect, layout_name)

    def test_idempotent_resend_does_not_move_data(self):
        eng, results = run_until(self.cfg, self.buffer, 7)
        before = self.buffer.copy()
        res = results[6][1]
        self.assertEqual(res.status, "completed")
        self.assertTrue(res.cached)
        # reader-2 仍借用 to_left#2，重送不重新搬运也不冲突
        self.assertEqual(bytes(self.buffer), bytes(before))
        self.assertIn("reader-2", eng.borrows)

    def test_borrow_unpublished_layout_fails(self):
        eng = ExchangeEngine(self.buffer, self.cfg["budget"])
        r = eng.borrow("to_left", 0, "early")
        self.assertFalse(r.ok)
        self.assertIn("不可出借中间状态", r.message)

    def test_borrow_conflicts_and_unknown_release(self):
        eng, _ = run_until(self.cfg, self.buffer, 1)
        r = eng.borrow("old_right", 0, "someone-else")
        self.assertFalse(r.ok)
        r = eng.borrow("old_right", 99, "reader-9")
        self.assertFalse(r.ok)
        self.assertEqual(eng.release("nobody")["status"], "error")

    def test_superseded_layout_cannot_be_borrowed(self):
        eng, _ = run_until(self.cfg, self.buffer, 5)
        self.assertTrue(eng.layouts["old_right"].superseded)
        r = eng.borrow("old_right", 0, "late")
        self.assertFalse(r.ok)


class InverseTests(unittest.TestCase):

    def setUp(self):
        self.cfg, self.buffer, self.original = fresh_case()
        self.eng, _ = run_until(self.cfg, self.buffer, 9)
        self.views, _ = build_specs(self.cfg)

    def test_inverse_restores_original_values(self):
        restore = view_matrix(self.buffer, self.views["restore"])
        expect = view_matrix(self.original, self.views["A"])
        np.testing.assert_array_equal(restore, expect)

    def test_inverse_preserves_stride_gaps_and_borrowed_tile(self):
        # 借用的 old_gap 落在 restore 步长空隙里，按真正触碰的字节判断不冲突
        self.assertEqual(bytes(self.buffer[175:181]), bytes(self.original[175:181]))
        self.assertEqual(bytes(self.buffer[191:197]), bytes(self.original[191:197]))
        self.assertIn("gap-reader", self.eng.borrows)

    def test_inverse_respects_declared_allow(self):
        cfg, buffer, original = fresh_case()
        eng, _ = run_until(cfg, buffer, 5)
        views, _ = build_specs(cfg)
        before = buffer.copy()
        # 授权缺一行 → 声明范围冲突，定位受影响 tile，什么都不写
        res = eng.inverse("to_right", views["restore"],
                          allow=[(165, 175), (181, 191)])
        self.assertEqual(res.status, "conflict")
        self.assertEqual(res.conflicts, [(197, 207)])
        self.assertTrue(res.affected_tiles)
        self.assertTrue(res.usable_layouts)
        self.assertEqual(bytes(buffer), bytes(before))

    def test_inverse_rejects_aliasing_output_view(self):
        cfg, buffer, original = fresh_case()
        eng, _ = run_until(cfg, buffer, 5)
        before = buffer.copy()
        # 零步长写视图：两个可写逻辑元素占同一位置
        bad = ViewSpec((3, 5), 220, (0, 2), "<i2")
        res = eng.inverse("to_right", bad, allow=[(220, 232)])
        self.assertEqual(res.status, "unavailable")
        self.assertIn("同一位置", res.message)
        self.assertEqual(bytes(buffer), bytes(before))

    def test_inverse_unavailable_for_superseded_layout(self):
        cfg, buffer, original = fresh_case()
        eng, _ = run_until(cfg, buffer, 5)
        views, _ = build_specs(cfg)
        res = eng.inverse("old_left", views["restore"],
                          allow=[(165, 175), (181, 191), (197, 207)])
        self.assertEqual(res.status, "unavailable")


class BudgetTests(unittest.TestCase):

    def test_tiny_budget_rejects_and_keeps_everything_valid(self):
        cfg, buffer, original = fresh_case()
        views, transfers = build_specs(cfg)
        eng = ExchangeEngine(buffer, 2)  # 放不下一次换位暂存
        res = eng.exchange("swap", [transfers[0], transfers[1]])
        self.assertEqual(res.status, "rejected")
        self.assertTrue(res.conflicts)  # 让调用者看到冲突区间
        self.assertEqual(bytes(buffer), bytes(original))
        self.assertNotIn("to_right", eng.layouts)

    def test_peak_staging_within_budget(self):
        cfg, buffer, _ = fresh_case()
        eng, results = run_until(cfg, buffer, 5)
        res = results[4][1]
        self.assertLessEqual(res.metrics["peak_staging"], cfg["budget"])

    def test_scale_swap_bitwise_and_budget(self):
        from replay_events import run_scale
        cfg, samples, _ = load_case(REQUEST)
        res, elapsed, checks = run_scale(cfg, samples)
        self.assertTrue(res.ok, res.message)
        for name, ok, detail in checks:
            self.assertTrue(ok, f"{name} {detail}")
        # 不能通过变换数值表示释放预算：暂存必须是真实源字节副本
        self.assertLessEqual(res.metrics["peak_staging"], cfg["scale"]["budget"])


class VersionTests(unittest.TestCase):
    """延后登记按原始源版本核对。"""

    def test_stale_source_version_rejects(self):
        cfg, buffer, original = fresh_case()
        views, transfers = build_specs(cfg)
        eng = ExchangeEngine(buffer, cfg["budget"])
        eng.register_layout("pin", {"base": 40, "shape": [1, 2], "tile": [1, 2],
                                    "dtype": "<i2", "pad": 0})
        eng.borrow("pin", 0, "holder")  # 钉住 [40,44)，迫使 swap 延后
        r1 = eng.exchange("swap", [transfers[0], transfers[1]])
        self.assertEqual(r1.status, "deferred")
        # 另一组写入覆盖了 swap 的源区间 [0,30)
        src = ViewSpec((1, 4), 200, (4, 2), "<i2")
        t = TransferSpec(src, "clobber", (0, 1), (1, 4), 0, 0, ((0, 16),))
        r2 = eng.exchange("other", [t])
        self.assertTrue(r2.ok, r2.message)
        eng.release("holder")
        r3 = eng.exchange("swap", [transfers[0], transfers[1]])
        self.assertEqual(r3.status, "rejected")
        self.assertIn("原版本无法读取", r3.message)
        self.assertTrue(r3.conflicts)


class RandomizedTests(unittest.TestCase):
    """随机视图/分块下的正向-逆向往返与对换原值语义。"""

    def test_forward_inverse_roundtrip(self):
        rng = np.random.default_rng(20261127)
        for _ in range(30):
            buffer = rng.integers(0, 256, size=4096, dtype=np.uint8)
            original = buffer.copy()
            es = int(rng.choice([1, 2]))
            dt = "u1" if es == 1 else "<i2"
            n0 = int(rng.integers(1, 7))
            n1 = int(rng.integers(1, 7))
            # 随机源视图：允许负步长与零步长广播读
            s0 = int(rng.integers(-3, 4)) * es
            s1 = int(rng.integers(-3, 4)) * es
            lo = min(0, (n0 - 1) * s0) + min(0, (n1 - 1) * s1)
            hi = max(0, (n0 - 1) * s0) + max(0, (n1 - 1) * s1) + es
            base = 512 - lo
            assert base + hi <= 1024
            view = ViewSpec((n0, n1), base, (s0, s1), dt)
            order = (1, 0) if rng.random() < 0.7 else (0, 1)
            o_shape = (n0, n1) if order == (0, 1) else (n1, n0)
            tile = (int(rng.integers(1, 5)), int(rng.integers(1, 5)))
            g = (-(-o_shape[0] // tile[0]), -(-o_shape[1] // tile[1]))
            total = g[0] * g[1] * tile[0] * tile[1] * es
            pad = int(rng.integers(-3, 4)) if es == 2 else int(rng.integers(0, 4))
            eng = ExchangeEngine(buffer, budget=64)
            res = eng.exchange("g", [TransferSpec(view, "L", order, tile,
                                                  2048, pad,
                                                  ((2048, 2048 + total),))])
            self.assertTrue(res.ok, res.message)
            m = view_matrix(original, view)
            expect = tiled_transpose_bytes(m, tile, pad, order)
            self.assertEqual(bytes(buffer[2048:2048 + total]), expect)
            # 逆向写回到带空隙的随机视图，未授权字节不得被覆盖
            # 步长需保证逻辑元素位置互不重叠（|t0| >= n1*|t1|）
            k1 = int(rng.integers(1, 4))
            t1 = k1 * es * int(rng.choice([1, -1]))
            k0 = int(rng.integers(n1 * k1, n1 * k1 + 4))
            t0 = k0 * es * int(rng.choice([1, -1]))
            lo2 = min(0, (n0 - 1) * t0) + min(0, (n1 - 1) * t1)
            hi2 = max(0, (n0 - 1) * t0) + max(0, (n1 - 1) * t1) + es
            base2 = 3072 - lo2
            assert base2 + hi2 <= 4096
            back = ViewSpec((n0, n1), base2, (t0, t1), dt)
            allow = back.touched_intervals()
            r2 = eng.inverse("L", back, allow=allow)
            self.assertTrue(r2.ok, r2.message)
            got = view_matrix(buffer, back)
            np.testing.assert_array_equal(got, m)
            # 空隙保持
            covered = np.zeros(4096, dtype=bool)
            for s, e in allow:
                covered[s:e] = True
            gap = ~covered
            self.assertTrue(np.array_equal(buffer[3072:4096][gap[3072:]],
                                           original[3072:4096][gap[3072:]]))

    def test_random_swap_snapshot_semantics(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            buffer = rng.integers(0, 256, size=2048, dtype=np.uint8)
            original = buffer.copy()
            n0 = int(rng.integers(1, 6))
            n1 = int(rng.integers(1, 6))
            tile = (int(rng.integers(1, 4)), int(rng.integers(1, 4)))
            o_shape = (n1, n0)
            g = (-(-o_shape[0] // tile[0]), -(-o_shape[1] // tile[1]))
            total = g[0] * g[1] * tile[0] * tile[1] * 2
            va = ViewSpec((n0, n1), 100, (2 * n1, 2), "<i2")
            vb = ViewSpec((n0, n1), 1000, (2 * n1, 2), "<i2")
            eng = ExchangeEngine(buffer, budget=4096)
            res = eng.exchange("swap", [
                TransferSpec(va, "ra", (1, 0), tile, 1000, -1,
                             ((1000, 1000 + total),)),
                TransferSpec(vb, "rb", (1, 0), tile, 100, -1,
                             ((100, 100 + total),))])
            self.assertTrue(res.ok, res.message)
            ma = view_matrix(original, va)
            mb = view_matrix(original, vb)
            self.assertEqual(bytes(buffer[1000:1000 + total]),
                             tiled_transpose_bytes(ma, tile, -1))
            self.assertEqual(bytes(buffer[100:100 + total]),
                             tiled_transpose_bytes(mb, tile, -1))
            self.assertLessEqual(res.metrics["peak_staging"], 4096)

    def test_long_cycles_with_padding_under_tight_budget(self):
        # 长换位环 + 尾块填充：分块轮换在预算内完成，bitwise 等于逻辑映射
        rng = np.random.default_rng(1)
        n, es = 96, 2
        nbytes = n * n * es
        tile = (5, 7)
        g = (-(-n // tile[0]), -(-n // tile[1]))
        total = g[0] * g[1] * tile[0] * tile[1] * es
        off = total
        buffer = rng.integers(0, 256, size=2 * off + 256, dtype=np.uint8)
        original = buffer.copy()
        shape = (n, n)
        strides = (n * es, es)
        eng = ExchangeEngine(buffer, budget=64)
        res = eng.exchange("swap", [
            TransferSpec(ViewSpec(shape, 0, strides, "<i2"), "R", (1, 0),
                         tile, off, 0, ((off, off + total),)),
            TransferSpec(ViewSpec(shape, off, strides, "<i2"), "L", (1, 0),
                         tile, 0, 0, ((0, total),))])
        self.assertTrue(res.ok, res.message)
        self.assertGreater(max(res.metrics["cycles"]), 64 // es)  # 确有长环
        self.assertLessEqual(res.metrics["peak_staging"], 64)
        m0 = original[0:nbytes].view("<i2").reshape(shape).copy()
        m1 = original[off:off + nbytes].view("<i2").reshape(shape).copy()
        self.assertEqual(bytes(buffer[off:off + total]),
                         tiled_transpose_bytes(m0, tile, 0))
        self.assertEqual(bytes(buffer[0:total]),
                         tiled_transpose_bytes(m1, tile, 0))


class MaterialDrivenTests(unittest.TestCase):
    """端到端：完整事件流与全部复核。"""

    def test_full_replay_passes_all_checks(self):
        from replay_events import verify_replay, run_scale
        cfg, samples, buffer = load_case(REQUEST)
        original = buffer.copy()
        eng, results = replay_events(cfg, buffer)
        checks = verify_replay(eng, buffer, original, cfg)
        for name, ok, detail in checks:
            self.assertTrue(ok, f"{name} {detail}")
        res, _, scale_checks = run_scale(cfg, samples)
        self.assertTrue(res.ok)
        for name, ok, detail in scale_checks:
            self.assertTrue(ok, f"{name} {detail}")
        # 事件状态序列符合预期
        statuses = [r.status if not isinstance(r, dict) else r["status"]
                    for _, r in results]
        self.assertEqual(statuses, ["ok", "deferred", "completed", "released",
                                    "completed", "ok", "completed", "ok",
                                    "completed"])


if __name__ == "__main__":
    unittest.main()
