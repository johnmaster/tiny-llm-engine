"""CPU unit tests for Split-KV heuristics and PiecewisePackedGraph bucket/replay logic."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tinyllm.attention.triton_paged import choose_decode_num_kv_splits
from tinyllm.model_executor.torch_backend.piecewise_graph import (
    PiecewisePackedGraph,
    _CapturedPiecewiseBucket,
    choose_piecewise_bucket,
)


class _DummySlice:
    def __init__(self, parent: "_DummyArray", sl: slice) -> None:
        self._parent = parent
        self._sl = sl

    def copy_(self, src) -> None:
        self._parent.data[self._sl] = list(src.data)

    def zero_(self) -> None:
        start, stop, _ = self._sl.indices(len(self._parent.data))
        self._parent.data[start:stop] = [0] * (stop - start)

    @property
    def data(self):
        return self._parent.data[self._sl]


class _DummyArray:
    def __init__(self, data) -> None:
        self.data = list(data)

    def size(self, dim: int) -> int:
        assert dim == 0
        return len(self.data)

    def numel(self) -> int:
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _DummySlice(self, key)
        return self.data[key]

    def index_select(self, dim: int, indices: "_DummyArray") -> "_DummyArray":
        assert dim == 0
        return _DummyArray([self.data[i] for i in indices.data])


class _FakeOOMError(RuntimeError):
    pass


class KernelAndGraphLogicTest(TestCase):
    def test_choose_decode_num_kv_splits_is_bucket_aligned_and_bounded(self):
        # Small batches are capped at 4 splits to avoid empty-split overhead on short sequences.
        self.assertEqual(choose_decode_num_kv_splits(1, 32), 4)
        self.assertEqual(choose_decode_num_kv_splits(2, 32), 2)
        # Non-power-of-2 eager batch sizes align with their power-of-2 CUDA Graph bucket!
        self.assertEqual(
            choose_decode_num_kv_splits(3, 32), choose_decode_num_kv_splits(4, 32)
        )
        self.assertEqual(choose_decode_num_kv_splits(4, 32), 2)
        self.assertEqual(
            choose_decode_num_kv_splits(5, 32), choose_decode_num_kv_splits(8, 32)
        )
        self.assertEqual(choose_decode_num_kv_splits(8, 32), 1)
        self.assertEqual(choose_decode_num_kv_splits(16, 32), 1)
        for batch in (1, 2, 3, 5, 8, 16, 64):
            splits = choose_decode_num_kv_splits(batch, 32)
            self.assertEqual(splits & (splits - 1), 0)
            self.assertGreaterEqual(splits, 1)
            self.assertLessEqual(splits, 4)

    def test_choose_piecewise_bucket_bounds(self):
        self.assertIsNone(choose_piecewise_bucket(0, 64))
        self.assertIsNone(choose_piecewise_bucket(-1, 64))
        self.assertIsNone(choose_piecewise_bucket(65, 64))
        self.assertEqual(choose_piecewise_bucket(1, 64), 1)
        self.assertEqual(choose_piecewise_bucket(2, 64), 2)
        self.assertEqual(choose_piecewise_bucket(3, 64), 4)
        self.assertEqual(choose_piecewise_bucket(5, 64), 8)
        self.assertEqual(choose_piecewise_bucket(33, 64), 64)
        self.assertEqual(choose_piecewise_bucket(50, 48), None)
        self.assertEqual(choose_piecewise_bucket(40, 48), 48)

    def test_piecewise_graph_replays_only_active_tokens_through_attention_and_handles_oom(self):
        replayed: list[str] = []
        attn_lengths: list[int] = []

        class _FakeGraph:
            def __init__(self, label: str) -> None:
                self.label = label

            def replay(self) -> None:
                replayed.append(self.label)

        layers = [SimpleNamespace(self_attn=f"attn-{i}") for i in range(2)]
        backend = SimpleNamespace(
            torch=SimpleNamespace(OutOfMemoryError=_FakeOOMError),
            model=SimpleNamespace(
                model=SimpleNamespace(layers=layers),
                lm_head=lambda x: _DummyArray([v * 10 for v in x.data]),
            ),
            _attention_layers=[("layer0", "sdpa"), ("layer1", "sdpa")],
            _attention_calls={"layer0": 0, "layer1": 0},
        )
        graph = PiecewisePackedGraph(backend, max_tokens=16)

        def fake_capture(bucket_size: int) -> _CapturedPiecewiseBucket:
            if bucket_size == 8:
                raise _FakeOOMError("capture oom")
            return _CapturedPiecewiseBucket(
                bucket_size=bucket_size,
                prologue=_FakeGraph(f"prologue-{bucket_size}"),
                bridges=[_FakeGraph(f"bridge0-{bucket_size}")],
                epilogue=_FakeGraph(f"epilogue-{bucket_size}"),
                input_ids=_DummyArray([99] * bucket_size),
                position_ids=_DummyArray([99] * bucket_size),
                q=_DummyArray(list(range(bucket_size))),
                k=_DummyArray(list(range(bucket_size))),
                v=_DummyArray(list(range(bucket_size))),
                attn_out=_DummyArray([0] * bucket_size),
                final_hidden=_DummyArray([100 + i for i in range(bucket_size)]),
            )

        def fake_attention(_backend, _module, _ctx, q, k, v):
            attn_lengths.append(len(q.data))
            return _DummyArray([x + 1 for x in q.data])

        with patch.object(graph, "_capture", side_effect=fake_capture) as cap, patch(
            "tinyllm.model_executor.torch_backend.piecewise_graph._packed_attention_forward",
            side_effect=fake_attention,
        ):
            # 3 tokens -> bucket 4, only 3 active tokens sent to attention, 4th padded to 0.
            logits = graph.run(
                _DummyArray([11, 12, 13]),
                _DummyArray([0, 1, 2]),
                _DummyArray([0, 2]),
                {"mode": "packed"},
            )
            self.assertEqual(logits.data, [1000, 1020])
            self.assertEqual(attn_lengths, [3, 3])
            self.assertEqual(replayed, ["prologue-4", "bridge0-4", "epilogue-4"])
            self.assertEqual(backend._attention_calls, {"layer0": 1, "layer1": 1})
            self.assertEqual(graph._captures[4].input_ids.data, [11, 12, 13, 0])
            self.assertEqual(graph.replays, 1)

            # Empty logits_indices (pure non-final chunked prefill) works cleanly and reuses bucket 4.
            empty_logits = graph.run(
                _DummyArray([21, 22, 23, 24]),
                _DummyArray([0, 1, 2, 3]),
                _DummyArray([]),
                {"mode": "packed"},
            )
            self.assertEqual(empty_logits.data, [])
            self.assertEqual(cap.call_count, 1)
            self.assertEqual(graph.replays, 2)

            # Bucket 8 OOM disables ONLY bucket 8 and falls back to returning None.
            with self.assertLogs(graph.__module__, level="WARNING"):
                self.assertIsNone(
                    graph.run(
                        _DummyArray([1] * 6),
                        _DummyArray(list(range(6))),
                        _DummyArray([5]),
                        {"mode": "packed"},
                    )
                )
            # Second call to disabled bucket 8 does not retry _capture.
            self.assertIsNone(
                graph.run(
                    _DummyArray([1] * 6),
                    _DummyArray(list(range(6))),
                    _DummyArray([5]),
                    {"mode": "packed"},
                )
            )
            self.assertEqual(cap.call_count, 2)
            self.assertEqual(graph._disabled_sizes, {8})

        graph.reset()
        self.assertEqual(graph._captures, {})
        self.assertEqual(graph._disabled_sizes, set())

    def test_attention_output_capture_clones_before_in_place_fused_norm(self):
        from tinyllm.model_executor.torch_backend.backend import TorchCausalLMBackend

        class _FakeTensor:
            def __init__(self, values: list[float]) -> None:
                self.values = values

            def detach(self) -> "_FakeTensor":
                return self

            def clone(self) -> "_FakeTensor":
                return _FakeTensor(list(self.values))

        hooks = []

        class _FakeAttn:
            def __init__(self) -> None:
                self.config = SimpleNamespace(_attn_implementation="sdpa")

            def register_forward_hook(self, fn) -> None:
                hooks.append(fn)

        backend = object.__new__(TorchCausalLMBackend)
        backend.torch = SimpleNamespace(Tensor=_FakeTensor)
        backend._paged_context = None
        backend.model_adapter = SimpleNamespace(
            name="qwen3",
            find_attention_modules=lambda _model: [("layers.0.self_attn", _FakeAttn())],
        )
        backend.model = SimpleNamespace()
        backend._configure_attention_layers("sdpa")

        captured = {}
        backend._attention_output_capture = captured
        attn_out = _FakeTensor([1.0, 2.0, 3.0])
        hooks[0](None, (), (attn_out, None))
        # Simulate fused_add_rms_norm overwriting attention_output in place.
        attn_out.values[:] = [9.0, 9.0, 9.0]
        self.assertEqual(captured["layers.0.self_attn"].values, [1.0, 2.0, 3.0])
