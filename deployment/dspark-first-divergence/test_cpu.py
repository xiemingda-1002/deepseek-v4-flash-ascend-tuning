"""CPU contracts for source anchoring, real buffer layout and causal pairing."""

import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace as NS
import unittest

import compare
import install
import observer


class CpuTensor:
    def __init__(self, data):
        self.data = data
        self.shape = (len(data),)
        if data and isinstance(data[0], list):
            self.shape += (len(data[0]),)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.data

    def numpy(self):
        return self

    def astype(self, dtype, copy):
        assert dtype == "<i4" and copy is False
        return self

    def tobytes(self):
        return struct.pack(f"<{len(self.data)}i", *self.data)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            row, selection = index
            return CpuTensor(self.data[row][selection])
        return self.data[index]

    def __ge__(self, value):
        return CpuTensor([token >= value for token in self.data])

    def __lt__(self, value):
        return CpuTensor([token < value for token in self.data])

    def __and__(self, other):
        return CpuTensor([a and b for a, b in zip(self.data, other.data)])

    def all(self):
        return all(self.data)


def fixture(q=88):
    count = q // observer.WIDTH
    batch = NS(
        num_tokens=q, num_reqs=count, num_tokens_after_padding=q, num_reqs_after_padding=count,
        has_prefill=False, has_structured_output_reqs=False, req_ids=[f"probe-{i}" for i in range(count)],
        num_draft_tokens=7 * count, num_draft_tokens_per_req=[7] * count,
        num_scheduled_tokens=[8] * count, cu_num_logits_np=list(range(0, q + 1, 8)),
        prefill_len_np=[4] * count, seq_lens=CpuTensor([13] * count), idx_mapping_np=list(range(count)),
    )
    state = NS(total_len=NS(gpu=CpuTensor([6] * count)),
               all_token_ids=NS(gpu=CpuTensor([[1, 2, 3, 4, 91, 70]] * count)))
    args = (state, batch, list(range(count)), CpuTensor(list(range(70, 78)) * count),
            CpuTensor(list(range(5, 13)) * count), CpuTensor([[71, 72, 90] + [-999] * 5] * count),
            CpuTensor([3] * count), CpuTensor([5] * count))
    return batch, args


class Contracts(unittest.TestCase):
    def test_runtime_layout_both_and_skip_wrong_geometry(self):
        for q in (88, 96):
            batch, args = fixture(q)
            self.assertTrue(observer._eligible_batch(batch, "probe-", q))
            row = observer.read_wave(*args)["requests"][0]
            self.assertEqual(row["target"], [71, 72, 90])
            self.assertEqual(row["draft"], list(range(71, 78)))
            self.assertEqual(row["history_sha256"], observer.sha256(struct.pack("<6i", 1, 2, 3, 4, 91, 70)).hexdigest())
            self.assertFalse(observer._eligible_batch(batch, "other-", 0))
            batch.has_prefill = True
            self.assertFalse(observer._eligible_batch(batch, "probe-", q))

    def test_history_anchor_and_target_must_be_stock(self):
        _, args = fixture()
        args[0].all_token_ids.gpu.data[0] = [1, 2, 3, 4, 91, 69]
        with self.assertRaisesRegex(ValueError, "history anchor"):
            observer.read_wave(*args)
        _, args = fixture()
        args[5].data[0] = [71, 72, 73] + [-999] * 5
        with self.assertRaisesRegex(ValueError, "first rejection"):
            observer.read_wave(*args)

    def test_native_greedy_attribution_and_unvisited_rows(self):
        _, args = fixture()
        stock = observer.read_wave(*args)["requests"][0]
        other = copy.deepcopy(stock)
        other["draft"][1] = 99
        other.update(target=[71, 72], num_rejected=6)
        self.assertEqual(compare.first_difference(stock, other)["kind"], "consumed_draft")
        other = copy.deepcopy(stock)
        other["target"][-1] = 93
        self.assertEqual(compare.first_difference(stock, other)["kind"], "target")
        other["draft"][2] = 99
        self.assertEqual(compare.first_difference(stock, other)["kind"], "both")
        other = copy.deepcopy(stock)
        other["draft"][-1] = 99
        self.assertIsNone(compare.first_difference(stock, other))
        stock["target"] = stock["draft"] + [100]
        other = copy.deepcopy(stock)
        other["target"][-1] = 101
        self.assertEqual(compare.first_difference(stock, other)["kind"], "target_bonus")

    def test_multi_request_lockstep_and_receipt_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = tmp / "rank0.json"
            _, args = fixture()
            observer.Capture(tmp, 1, 0).record(*args)
            left = compare.read_receipt(path)
            self.assertEqual(compare.compare(left, left)["matched_rows"], 11)
            receipt = json.loads(path.read_text())
            receipt["waves"][0]["requests"].reverse()
            rows = receipt["waves"][0]["requests"]
            receipt["waves"][0]["selector"] = observer.cohort_selector(88, ((row["id"], row["position"]) for row in rows))
            path2 = tmp / "other.json"
            path2.write_text(json.dumps(receipt))
            self.assertEqual(compare.compare(left, compare.read_receipt(path2))["matched_waves"], 0)
            receipt["waves"][0]["requests"].reverse()
            receipt["waves"][0]["selector"] = json.loads(path.read_text())["waves"][0]["selector"]
            receipt["waves"][0]["requests"][0]["history_sha256"] = "0" * 64
            path2.write_text(json.dumps(receipt))
            self.assertEqual(compare.compare(left, compare.read_receipt(path2))["matched_waves"], 0)
            receipt["complete"] = False
            path2.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                compare.read_receipt(path2)

    def test_exact_selector_search_ignores_unrelated_eligible_waves(self):
        _, args = fixture()
        wave = observer.read_wave(*args)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            capture = observer.Capture(tmp, 1, 0, wave["selector"], scan=2)
            args[1].req_ids.reverse()
            capture.record(*args)
            self.assertFalse((tmp / "rank0.json").exists())
            args[1].req_ids.reverse()
            capture.record(*args)
            self.assertTrue(compare.read_receipt(tmp / "rank0.json"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            capture = observer.Capture(tmp, 1, 0, "0" * 64, scan=1)
            capture.record(*args)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                compare.read_receipt(tmp / "rank0.json")

    def test_source_stage_and_returns_byte_exact(self):
        if ROOTS is None:
            self.skipTest("pass --roots UPSTREAM ASCEND for fixed sources")
        upstream, ascend = ROOTS
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            fixed = install.checked(upstream, install.PINNED_UPSTREAM)
            for name, original in fixed.items():
                path = scratch / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(original)
            with contextlib.redirect_stdout(io.StringIO()):
                install.stage(scratch, ascend, True)
                self.assertFalse((scratch / install.HELPER).exists())
                install.stage(scratch, ascend, False)
            patched_runner = (scratch / install.RUNNER).read_text()
            patched_verifier = (scratch / install.VERIFIER).read_text()
            self.assertEqual(patched_runner.replace(install.IMPORT, "").replace(install.MARK, ""),
                             fixed[install.RUNNER])
            self.assertEqual(patched_verifier.replace(install.IMPORT, "").replace(install.CAPTURE, ""),
                             fixed[install.VERIFIER])
            (scratch / install.HELPER).unlink()
            (scratch / install.RUNNER).write_text(fixed[install.RUNNER] + "\n")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                install.stage(scratch, ascend, False)
            self.assertFalse((scratch / install.HELPER).exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs=2, type=Path, metavar=("UPSTREAM", "ASCEND"))
    args = parser.parse_args()
    ROOTS = args.roots
    unittest.main(argv=[__file__])
