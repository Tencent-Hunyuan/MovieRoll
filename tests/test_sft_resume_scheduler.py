# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.

"""Regression tests for the SFT resume LR desync (issue #57).

A NaN/Inf gradient norm skips optimizer.step()/lr_scheduler.step() but the boundary still counts in
`update_steps`. Resume must rebuild the LR scheduler at the number of optimizer steps actually taken
(`scheduler_steps`), while old checkpoints without that field fall back to `update_steps`.

Runs without torch: the counting/resume logic lives in movieroll.utils.helpers (stdlib + loguru only),
and the wiring inside train.py's training loop is checked through its AST.
"""

import ast
import pickle
import sys
import types
import unittest
from pathlib import Path

# helpers.py only needs loguru's logger; stub it when the real package is absent so the tests stay CPU-only.
try:
    import loguru  # noqa: F401
except ImportError:
    _loguru = types.ModuleType("loguru")

    class _StubLogger:
        def info(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    _loguru.logger = _StubLogger()
    sys.modules["loguru"] = _loguru

from movieroll.utils.helpers import ScalarStates, resumed_lr_init_steps

TRAIN_PY = Path(__file__).resolve().parents[1] / "movieroll" / "train.py"


def _run_update_boundaries(states, num_updates, skipped_at=()):
    """Apply the same counter updates train.py applies at each grad-accumulation update boundary.

    Every boundary counts in update_steps/current_run_update_steps; only a boundary where
    optimizer.step()/lr_scheduler.step() actually ran also counts in scheduler_steps.
    """
    for i in range(num_updates):
        if i not in skipped_at:
            states.add(scheduler_steps=1)  # else branch: optimizer.step(); lr_scheduler.step()
        states.add(update_steps=1, current_run_update_steps=1)


def _save_and_resume(states, world_size=1):
    """Round-trip through the on-disk format: pickle of to_dict() entries, then from_pretrained."""
    raw = pickle.loads(pickle.dumps([states.to_dict() for _ in range(world_size)]))
    resumed = ScalarStates.from_pretrained(raw, rank=0, world_size=world_size, default_rank0_ss=False)
    return resumed, raw


class _RefLambdaLR:
    """Position semantics of torch.optim.lr_scheduler.LambdaLR without torch.

    Like LambdaLR, the constructor steps once, so last_epoch=k-1 lands the LR at position k.
    """

    def __init__(self, base_lr, lr_lambda, last_epoch=-1):
        self.base_lr = base_lr
        self.lr_lambda = lr_lambda
        self.last_epoch = last_epoch
        self.lr = None
        self.step()

    def step(self):
        self.last_epoch += 1
        self.lr = self.base_lr * self.lr_lambda(self.last_epoch)


def _warmup_decay(step, warmup=10, total=200):
    if step < warmup:
        return step / warmup
    return max(0.0, 1.0 - (step - warmup) / (total - warmup))


class ResumeSchedulerPositionTests(unittest.TestCase):
    def test_skipped_step_does_not_advance_resumed_lr_position(self):
        # The issue's trace: 100 clean updates, then one NaN/Inf grad at update 101.
        states = ScalarStates(lr=1e-4)
        _run_update_boundaries(states, 101, skipped_at={100})
        self.assertEqual(states.update_steps, 101)  # checkpoint cadence / step budget unchanged
        self.assertEqual(states.scheduler_steps, 100)

        resumed, raw = _save_and_resume(states)
        self.assertEqual(resumed_lr_init_steps(resumed, raw), 100)

    def test_resumed_lr_matches_uninterrupted_run(self):
        states = ScalarStates(lr=1e-4)
        _run_update_boundaries(states, 101, skipped_at={100})
        resumed, raw = _save_and_resume(states)

        continuous = _RefLambdaLR(1e-4, _warmup_decay)
        for _ in range(100):  # the optimizer actually took 100 steps
            continuous.step()

        init_steps = resumed_lr_init_steps(resumed, raw)
        rebuilt = _RefLambdaLR(1e-4, _warmup_decay, last_epoch=init_steps - 1)
        self.assertEqual(rebuilt.last_epoch, continuous.last_epoch)
        self.assertAlmostEqual(rebuilt.lr, continuous.lr, places=12)

        # The pre-fix position (update_steps) would sit one step ahead on this decaying schedule.
        buggy = _RefLambdaLR(1e-4, _warmup_decay, last_epoch=states.update_steps - 1)
        self.assertNotAlmostEqual(buggy.lr, continuous.lr, places=12)

    def test_multiple_skips_accumulate_no_offset(self):
        states = ScalarStates(lr=1e-4)
        _run_update_boundaries(states, 50, skipped_at={3, 17, 42})
        resumed, raw = _save_and_resume(states)
        self.assertEqual(resumed.update_steps, 50)
        self.assertEqual(resumed_lr_init_steps(resumed, raw), 47)

    def test_all_updates_skipped_resumes_at_zero(self):
        # scheduler_steps=0 is a recorded value, not "missing": the LR must restart at position 0.
        states = ScalarStates(lr=1e-4)
        _run_update_boundaries(states, 5, skipped_at=set(range(5)))
        resumed, raw = _save_and_resume(states)
        self.assertEqual(resumed_lr_init_steps(resumed, raw), 0)

    def test_clean_run_resumes_at_update_steps(self):
        states = ScalarStates(lr=1e-4)
        _run_update_boundaries(states, 100)
        resumed, raw = _save_and_resume(states)
        self.assertEqual(resumed_lr_init_steps(resumed, raw), 100)

    def test_legacy_checkpoint_without_scheduler_steps_falls_back(self):
        # Checkpoints written before scheduler_steps existed must keep resuming at update_steps.
        legacy = ScalarStates(lr=1e-4)
        legacy.add(update_steps=101, current_run_update_steps=101)
        raw_dict = legacy.to_dict()
        del raw_dict["scheduler_steps"]
        raw = [raw_dict]
        resumed = ScalarStates.from_pretrained(raw, rank=0, world_size=1, default_rank0_ss=False)
        self.assertEqual(resumed_lr_init_steps(resumed, raw), 101)
        # A bare dict (single-rank save) takes the same path.
        self.assertEqual(resumed_lr_init_steps(resumed, raw_dict), 101)

    def test_legacy_single_rank_checkpoint_resumed_on_more_ranks(self):
        # from_pretrained's merge path (len(list) != world_size) must keep the fallback working.
        legacy = ScalarStates(lr=1e-4)
        legacy.add(update_steps=101, current_run_update_steps=101)
        raw = [legacy.to_dict()]
        del raw[0]["scheduler_steps"]
        resumed = ScalarStates.from_pretrained(raw, rank=2, world_size=4, default_rank0_ss=False)
        self.assertEqual(resumed.update_steps, 101)
        self.assertEqual(resumed_lr_init_steps(resumed, raw), 101)

    def test_scheduler_steps_survives_checkpoint_round_trip(self):
        states = ScalarStates(lr=1e-4)
        _run_update_boundaries(states, 30, skipped_at={7})
        resumed, _ = _save_and_resume(states, world_size=4)
        self.assertEqual(resumed.scheduler_steps, 29)
        self.assertEqual(resumed.update_steps, 30)
        self.assertEqual(resumed.current_run_update_steps, 30)
        # Unknown future fields must still be dropped, not crash the load.
        extra = states.to_dict()
        extra["some_future_counter"] = 1
        ScalarStates.from_pretrained(extra)


def _calls_in(node):
    """All (object_name, method_name, keyword_names) calls inside an AST node."""
    found = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
            found.append((n.func.value.id, n.func.attr, {kw.arg for kw in n.keywords}))
    return found


class TrainLoopWiringTests(unittest.TestCase):
    """Check the actual train.py wiring without importing it (it pulls in torch/FSDP at module level)."""

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(TRAIN_PY.read_text())

    def _grad_norm_skip_if(self):
        matches = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.If) or not isinstance(node.test, ast.BoolOp):
                continue
            for part in node.test.values:
                if (
                    isinstance(part, ast.Call)
                    and isinstance(part.func, ast.Attribute)
                    and isinstance(part.func.value, ast.Name)
                    and part.func.value.id == "torch"
                    and part.func.attr in ("isnan", "isinf")
                    and part.args
                    and isinstance(part.args[0], ast.Name)
                    and part.args[0].id == "grad_norm_"
                ):
                    matches.append(node)
                    break
        self.assertEqual(len(matches), 1, "expected exactly one NaN/Inf grad-norm skip branch")
        return matches[0]

    def test_scheduler_steps_incremented_only_when_scheduler_stepped(self):
        node = self._grad_norm_skip_if()
        skip_calls = _calls_in(ast.Module(body=node.body, type_ignores=[]))
        step_calls = _calls_in(ast.Module(body=node.orelse, type_ignores=[]))

        for name, method, _ in skip_calls:
            self.assertNotIn((name, method), [("optimizer", "step"), ("lr_scheduler", "step")])
        self.assertFalse(any(kw == "scheduler_steps" for _, _, kws in skip_calls for kw in kws))

        self.assertIn(("optimizer", "step", set()), step_calls)
        self.assertIn(("lr_scheduler", "step", set()), step_calls)
        self.assertTrue(
            any(obj == "scalar_states" and meth == "add" and "scheduler_steps" in kws
                for obj, meth, kws in step_calls),
            "scheduler_steps must be counted in the same branch as lr_scheduler.step()",
        )

    def test_update_steps_still_counted_on_every_boundary(self):
        # The skipped boundary keeps counting in update_steps: checkpoint cadence, logging and the
        # max_train_steps budget must not change behaviour within a run.
        node = self._grad_norm_skip_if()
        parent = None
        for candidate in ast.walk(self.tree):
            if isinstance(candidate, ast.If) and any(child is node for child in ast.iter_child_nodes(candidate)):
                parent = candidate
        self.assertIsNotNone(parent, "skip branch must sit inside the is_update_step guard")
        boundary_calls = _calls_in(ast.Module(body=parent.body, type_ignores=[]))
        self.assertTrue(
            any(obj == "scalar_states" and meth == "add"
                and {"update_steps", "current_run_update_steps"} <= kws
                for obj, meth, kws in boundary_calls),
        )

    def test_resume_builds_scheduler_from_persisted_position(self):
        assignments = [
            n for n in ast.walk(self.tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "init_steps" for t in n.targets)
        ]
        calls = [
            n.value for n in assignments
            if isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
            and n.value.func.id == "resumed_lr_init_steps"
        ]
        self.assertEqual(len(calls), 1, "resume must take its LR position from resumed_lr_init_steps")
        self.assertEqual([a.id for a in calls[0].args if isinstance(a, ast.Name)],
                         ["scalar_states", "_scalar_states_list"])

        # get_scheduler still receives last_epoch=init_steps - 1 (the step before the first update).
        sched_calls = [
            n for n in ast.walk(self.tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "get_scheduler"
        ]
        self.assertEqual(len(sched_calls), 1)
        last_epoch = {kw.arg: kw.value for kw in sched_calls[0].keywords}.get("last_epoch")
        self.assertIsInstance(last_epoch, ast.BinOp)
        self.assertIsInstance(last_epoch.op, ast.Sub)
        self.assertIsInstance(last_epoch.left, ast.Name)
        self.assertEqual(last_epoch.left.id, "init_steps")


if __name__ == "__main__":
    unittest.main()
