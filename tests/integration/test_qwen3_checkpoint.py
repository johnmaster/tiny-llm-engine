"""CPU regression tests for the Qwen3 checkpoint and dense inference paths."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase, skipUnless
from unittest.mock import patch

try:
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config
    from transformers import Qwen3ForCausalLM as TransformersQwen3
except ImportError as exc:
    raise SkipTest(f"Qwen3 tests require Transformers with Qwen3 support: {exc}") from exc

from tinyllm.kv_cache import BlockTable, KVCacheOutOfBlocks
from tinyllm.model_executor.interfaces import (
    BackendBatchOutOfMemory,
    ScheduledRequestInput,
)
from tinyllm.model_executor.torch_backend import TorchCausalLMBackend
from tinyllm.model_executor.safetensors_checkpoint import SafetensorsCheckpoint
from tinyllm.model_executor.models.qwen3 import Qwen3ForCausalLM, load_qwen3


class Qwen3CheckpointTest(TestCase):
    def setUp(self):
        checkpoint = TemporaryDirectory()
        self.addCleanup(checkpoint.cleanup)
        self.path = Path(checkpoint.name)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2},
                                                 unk_token="[UNK]")),
            pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
        )
        tokenizer.save_pretrained(self.path)

    def reference_model(self, *, tied=False, attention_bias=False):
        config = Qwen3Config(
            vocab_size=32, hidden_size=32, intermediate_size=48, head_dim=8,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=32, pad_token_id=0, eos_token_id=1,
            tie_word_embeddings=tied, rope_theta=1000000.0, attention_bias=attention_bias,
        )
        config._attn_implementation = "sdpa"
        return TransformersQwen3(config).eval()

    def load_backend(
        self, dtype="float32", *, device="cpu", enable_cuda_graph_decode=False, max_num_seqs=2,
    ):
        backend = TorchCausalLMBackend(
            str(self.path), device=device, dtype=dtype,
            max_num_seqs=max_num_seqs, max_model_len=16, kv_block_size=4,
            enable_cuda_graph_decode=enable_cuda_graph_decode,
        )
        self.addCleanup(backend.release_kv_cache_storage)
        self.assertIsInstance(backend.model, Qwen3ForCausalLM)
        return backend

    @torch.inference_mode()
    def test_sharded_checkpoint_matches_transformers_for_prefill_and_cached_chunk(self):
        reference = self.reference_model(attention_bias=True)
        reference.save_pretrained(self.path, max_shard_size="4KB")
        index = json.loads((self.path / "model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        qkv_shards = {
            weight_map[f"model.layers.0.self_attn.{name}_proj.weight"]
            for name in ("q", "k", "v")
        }
        self.assertGreater(len(qkv_shards), 1)
        backend = self.load_backend()
        engine_model = backend.model
        self.assertEqual(len(backend._attention_modules), 2)
        source_layer = reference.model.layers[0]
        packed_layer = engine_model.model.layers[0]
        for tensor in ("weight", "bias"):
            expected = torch.cat([
                getattr(projection, tensor) for projection in (
                    source_layer.self_attn.q_proj,
                    source_layer.self_attn.k_proj,
                    source_layer.self_attn.v_proj,
                )
            ])
            torch.testing.assert_close(getattr(packed_layer.self_attn.qkv_proj, tensor), expected,
                                       rtol=0, atol=0)
        torch.testing.assert_close(
            packed_layer.mlp.gate_up_proj.weight,
            torch.cat((source_layer.mlp.gate_proj.weight, source_layer.mlp.up_proj.weight)),
            rtol=0, atol=0,
        )

        ids = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 0]])
        mask = (ids != 0).long()
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        states = packed_layer.input_layernorm(engine_model.model.embed_tokens(ids))
        rotary = engine_model.model.rotary_emb(states, positions)
        projection_inputs = {"position_embeddings": rotary}
        native_qkv = backend.model_adapter.project_qkv(
            backend, packed_layer.self_attn, states, projection_inputs,
        )
        transformers_qkv = backend.model_adapter.project_qkv(
            backend, source_layer.self_attn, states, projection_inputs,
        )
        torch.testing.assert_close(native_qkv, transformers_qkv)

        inputs = dict(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
        expected = reference(**inputs)
        actual = engine_model(**inputs)
        torch.testing.assert_close(actual.logits[mask.bool()], expected.logits[mask.bool()])

        next_inputs = dict(
            input_ids=torch.tensor([[9, 10], [11, 12]]),
            attention_mask=torch.cat((mask, torch.ones_like(mask[:, :2])), dim=1),
            position_ids=torch.tensor([[4, 5], [3, 4]]),
            use_cache=True,
        )
        actual_next = engine_model(**next_inputs, past_key_values=actual.past_key_values)
        expected_next = reference(**next_inputs, past_key_values=expected.past_key_values)
        torch.testing.assert_close(actual_next.logits, expected_next.logits)

        engine_model.config._attn_implementation = "eager"
        try:
            eager = engine_model(**inputs)
            torch.testing.assert_close(eager.logits[mask.bool()], expected.logits[mask.bool()])
        finally:
            engine_model.config._attn_implementation = "sdpa"

        rows = [
            self._alloc_row(backend, [2, 3, 4, 5], sample=True, decode=False, request_id="r0"),
            self._alloc_row(backend, [6, 7, 8], sample=True, decode=False, request_id="r1"),
        ]
        prefill = backend.execute_batch(rows)
        try:
            self.assertEqual([token for token, _ in prefill],
                             expected.logits[[0, 1], [3, 2]].argmax(dim=-1).tolist())
        finally:
            for row in rows:
                backend.kv_cache.release(row.block_table)

    def _alloc_row(
        self,
        backend: TorchCausalLMBackend,
        tokens: list[int],
        table: BlockTable | None = None,
        *,
        sample: bool = True,
        decode: bool = False,
        request_id: str = "",
    ) -> ScheduledRequestInput:
        old_len = table.token_count if table is not None else 0
        allocated, appended, cow = backend.kv_cache.manager.allocate_slots(table, len(tokens))
        return ScheduledRequestInput(
            tokens,
            sample=sample,
            decode=decode,
            request_id=request_id,
            block_table=allocated,
            new_block_ids=tuple(allocated.block_ids if (table is None or cow) else appended),
            old_token_count=old_len,
            resumed_from_preemption=cow,
        )

    def test_dense_prefill_reuses_pages_created_in_inference_mode(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        with torch.inference_mode():
            for layer_idx in range(backend.kv_cache.num_layers):
                backend.kv_cache.layer_pages(layer_idx, required_blocks=1)

        row = self._alloc_row(backend, [2, 3], sample=True, decode=False, request_id="r0")
        backend.execute_batch([row])
        backend.kv_cache.release(row.block_table)

    @torch.inference_mode()
    def test_packed_mixed_batch_matches_separate_execution(self):
        reference = self.reference_model()
        reference.save_pretrained(self.path)
        backend = self.load_backend()
        short = [2, 3, 4]
        short_row = self._alloc_row(backend, short, sample=True, decode=False, request_id="short")
        short_table = short_row.block_table
        self.addCleanup(backend.kv_cache.release, short_table)
        [(sampled, _)] = backend.execute_batch([short_row])

        rows = [
            self._alloc_row(
                backend, [sampled], short_table, sample=True, decode=True, request_id="short"
            ),
            self._alloc_row(
                backend, [6, 7, 8], None, sample=False, decode=False, request_id="long"
            ),
        ]
        long_table = rows[1].block_table
        self.addCleanup(backend.kv_cache.release, long_table)
        with patch.object(backend.model, "forward", wraps=backend.model.forward) as forward:
            [(short_token, _), (partial_token, _)] = backend.execute_batch(rows)
            forward.assert_called_once()
            inputs = forward.call_args.kwargs
            self.assertEqual(inputs["input_ids"].tolist(), [sampled, 6, 7, 8])
            self.assertEqual(inputs["position_ids"].tolist(), [3, 0, 1, 2])
            self.assertEqual(inputs["logits_indices"].tolist(), [0])
        self.assertIsNone(partial_token)
        expected = reference(torch.tensor([[*short, sampled]])).logits[0, -1].argmax().item()
        self.assertEqual(short_token, expected)
        self.assertEqual(short_table.token_count, 4)

        [(long_token, _)] = backend.execute_batch([
            self._alloc_row(
                backend, [9, 10], long_table, sample=True, decode=False, request_id="long"
            ),
        ])
        expected = reference(torch.tensor([[6, 7, 8, 9, 10]])).logits[0, -1].argmax().item()
        self.assertEqual(long_token, expected)
        self.assertEqual(long_table.token_count, 5)

    @torch.inference_mode()
    def test_packed_batch_can_compute_chunks_without_sampling(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        rows = [
            self._alloc_row(backend, [2, 3, 4], sample=False, decode=False, request_id="r0"),
            self._alloc_row(backend, [5], sample=False, decode=False, request_id="r1"),
        ]
        for row in rows:
            self.addCleanup(backend.kv_cache.release, row.block_table)
        with patch.object(backend.model.lm_head, "forward", wraps=backend.model.lm_head.forward) as head:
            results = backend.execute_batch(rows)
        self.assertEqual([token for token, _ in results], [None, None])
        self.assertEqual([row.block_table.token_count for row in rows], [3, 1])
        self.assertEqual(head.call_args.args[0].size(0), 0)

    def test_native_backend_uses_all_generation_config_eos_ids(self):
        reference = self.reference_model()
        reference.generation_config.eos_token_id = [1, 3]
        reference.save_pretrained(self.path)
        backend = self.load_backend()
        self.assertEqual(backend.eos_token_id, [1, 3])

        prefill_rows = [
            self._alloc_row(backend, [2], sample=True, decode=False, request_id="r0"),
            self._alloc_row(backend, [2], sample=True, decode=False, request_id="r1"),
        ]
        tables = [row.block_table for row in prefill_rows]
        for table in tables:
            self.addCleanup(backend.kv_cache.release, table)
        backend.execute_batch(prefill_rows)
        decode_rows = [
            self._alloc_row(backend, [2], tables[0], sample=True, decode=True, request_id="r0"),
            self._alloc_row(backend, [2], tables[1], sample=True, decode=True, request_id="r1"),
        ]
        logits = torch.zeros((2, backend._vocab_size))
        logits[0, 3] = 1.0
        logits[1, 4] = 1.0
        with patch.object(backend, "model", return_value=SimpleNamespace(logits=logits)):
            decoded = backend.execute_batch(decode_rows)
        self.assertEqual(decoded, [(3, True), (4, False)])

    def test_cuda_graph_request_on_cpu_uses_the_eager_backend(self):
        self.reference_model().save_pretrained(self.path)
        with self.assertLogs("tinyllm.model_executor.torch_backend.backend", level="WARNING"):
            backend = self.load_backend(enable_cuda_graph_decode=True)
        self.assertIsNone(backend._decode_graph)

    def test_cuda_graph_capture_oom_disables_only_its_batch_size(self):
        from tinyllm.model_executor.torch_backend.decode_graph import PagedDecodeGraph

        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        graph = PagedDecodeGraph(backend, max_pages=4, max_batch_size=4)
        store = backend.kv_cache
        positions = [1, 4, 1, 1]
        tables = [store.allocate(position) for position in positions]
        for table in tables:
            self.addCleanup(store.release, table)
            store.manager.allocate_slots(table, 1)
        working = tables
        snapshot = store.manager.snapshot()
        with patch.object(graph, "_capture", side_effect=torch.OutOfMemoryError("capture")) as capture:
            with self.assertLogs(graph.__module__, level="WARNING"):
                self.assertIsNone(graph.run([2], working[:1], [1]))
            self.assertIsNone(graph.run([2], working[:1], [1]))
            capture.assert_called_once()
        with patch.object(graph, "_capture") as capture, patch.object(graph, "_stage_inputs"):
            capture.return_value.output = torch.tensor([7, 8, 9, 99])
            self.assertEqual(graph.run([2, 3, 4, 5], working, positions), [7, 8, 9, 99])
            self.assertEqual(graph.run([2, 3, 4], working[:3], positions[:3]), [7, 8, 9])
            self.assertEqual(capture.call_count, 1)
            self.assertEqual(capture.call_args.args[0], 4)
            self.assertEqual(graph.replays, 2)
            self.assertEqual(store.manager.snapshot(), snapshot)
        token_data, page_data = graph._pack_inputs(4, [2, 3, 4], working[:3], positions[:3])
        self.assertEqual(token_data, [
            [2, 3, 4, 0], [1, 4, 1, 0],
            [working[0].block_ids[0] * 4 + 1, working[1].block_ids[1] * 4,
             working[2].block_ids[0] * 4 + 1, -1],
        ])
        self.assertEqual(page_data[:4], [2, 5, 2, 0])
        self.assertEqual(page_data[8:12], working[1].block_ids + [0, 0])
        self.assertEqual(page_data[-4:], [0, 0, 0, 0])

    @skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    def test_cuda_graph_decode_matches_eager_across_page_boundaries(self):
        from tinyllm.attention.triton_paged import triton
        from tinyllm.ops.cuda_kernels import load_cuda_kernels

        if triton is None or not load_cuda_kernels() or not hasattr(
            torch.ops.tinyllm_cuda, "reshape_and_cache",
        ):
            self.skipTest("requires Triton and the prebuilt CUDA kernels")
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend(
            device="cuda", dtype="float16", enable_cuda_graph_decode=True, max_num_seqs=8,
        )
        graph = backend._decode_graph
        self.assertIsNotNone(graph)
        store = backend.kv_cache
        prompts = [[2, 3, 4], [6, 7, 8, 9], [11, 12], [13, 14, 15, 16, 17]]
        graph_prefill = [
            self._alloc_row(backend, p, sample=True, decode=False, request_id=f"g{i}")
            for i, p in enumerate(prompts)
        ]
        eager_prefill = [
            self._alloc_row(backend, p, sample=True, decode=False, request_id=f"e{i}")
            for i, p in enumerate(prompts)
        ]
        graph_tables = [row.block_table for row in graph_prefill]
        eager_tables = [row.block_table for row in eager_prefill]
        for table in graph_tables + eager_tables:
            self.addCleanup(backend.kv_cache.release, table)
        backend.execute_batch(graph_prefill)
        backend.execute_batch(eager_prefill)
        shared = store.manager.fork(graph_tables[0])
        self.addCleanup(store.release, shared)
        shared_prefix = store.gather_layer(shared, 0)
        batches = [(0,), (0, 1), (0, 1, 2, 3), (3, 1, 0), (2, 0, 3), (1,), (0, 2)]
        for step, rows in enumerate(batches):
            with self.subTest(step=step, rows=rows):
                tokens = [5 + step + row for row in rows]
                g_rows = [
                    self._alloc_row(
                        backend, [tok], graph_tables[row], sample=True, decode=True, request_id=f"g{row}"
                    )
                    for tok, row in zip(tokens, rows)
                ]
                e_rows = [
                    self._alloc_row(
                        backend, [tok], eager_tables[row], sample=True, decode=True, request_id=f"e{row}"
                    )
                    for tok, row in zip(tokens, rows)
                ]
                actual = backend.execute_batch(g_rows)
                with patch.object(backend, "_decode_graph", None):
                    expected = backend.execute_batch(e_rows)
                self.assertEqual(actual, expected)
                for graph_table, eager_table in zip(graph_tables, eager_tables):
                    for layer in range(store.num_layers):
                        torch.testing.assert_close(
                            store.gather_layer(graph_table, layer),
                            store.gather_layer(eager_table, layer),
                        )

        self.assertEqual(graph.replays, len(batches))
        self.assertEqual(set(graph._captures), {1, 2, 4})
        self.assertNotEqual(graph_tables[0].block_ids[0], shared.block_ids[0])
        torch.testing.assert_close(store.gather_layer(shared, 0), shared_prefix, rtol=0, atol=0)
        self.assertIn("CUDA Graph replays: 7", backend.attention_summary())

    def test_allocate_slots_out_of_blocks_leaves_table_intact(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        prefill_rows = [
            self._alloc_row(backend, [2, 3, 4, 5], sample=True, decode=False, request_id="r0"),
            self._alloc_row(backend, [6, 7, 8, 9], sample=True, decode=False, request_id="r1"),
        ]
        tables = [row.block_table for row in prefill_rows]
        store = backend.kv_cache
        for table in tables:
            self.addCleanup(backend.kv_cache.release, table)
        backend.execute_batch(prefill_rows)
        held = store.allocate(store.manager.free_blocks * store.block_size)
        self.addCleanup(store.release, held)

        with self.assertRaises(KVCacheOutOfBlocks):
            store.manager.allocate_slots(tables[0], 1)
        self.assertEqual([table.token_count for table in tables], [4, 4])
        self.assertEqual(store.manager.free_blocks, 0)

    def test_paged_prefill_failure_preserves_existing_state_after_rollback(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        prefill_rows = [
            self._alloc_row(backend, [2, 3, 4, 5], sample=False, decode=False, request_id="p0"),
            self._alloc_row(backend, [6, 7, 8], sample=False, decode=False, request_id="p1"),
        ]
        prefix_table, table = [row.block_table for row in prefill_rows]
        self.addCleanup(backend.kv_cache.release, prefix_table)
        self.addCleanup(backend.kv_cache.release, table)
        backend.execute_batch(prefill_rows)
        store = backend.kv_cache
        forked = store.manager.fork(prefix_table)
        self.addCleanup(backend.kv_cache.release, forked)
        snapshot = store.manager.snapshot()
        preserved = tuple(tensor.clone() for tensor in store.gather_layer(table, 0))
        kernel = "tinyllm.model_executor.torch_backend.paged_forward._packed_attention_forward"
        for error, expected in (
            (RuntimeError("forward failed"), RuntimeError),
            (torch.OutOfMemoryError("forward failed"), BackendBatchOutOfMemory),
        ):
            with self.subTest(error=type(error)), patch(kernel, side_effect=error):
                t0, a0, _ = store.manager.allocate_slots(forked, 1)
                t1, a1, _ = store.manager.allocate_slots(table, 1)
                rows = [
                    ScheduledRequestInput(
                        [9], sample=True, decode=False,
                        request_id="f0", block_table=t0, new_block_ids=tuple(a0), old_token_count=4,
                    ),
                    ScheduledRequestInput(
                        [10], sample=True, decode=False,
                        request_id="p1", block_table=t1, new_block_ids=tuple(a1), old_token_count=3,
                    ),
                ]
                with self.assertRaisesRegex(expected, "forward failed"):
                    backend.execute_batch(rows)
                store.manager.rollback_slots(t0, 4, a0, created_table=False)
                store.manager.rollback_slots(t1, 3, a1, created_table=False)
                self.assertEqual(store.manager.snapshot(), snapshot)
                self.assertEqual(forked.token_count, 4)
                self.assertFalse(forked.released)
                self.assertEqual(table.token_count, 3)
                self.assertIsNone(backend._paged_context)
                torch.testing.assert_close(store.gather_layer(table, 0), preserved)

        rows = [
            self._alloc_row(backend, [9], forked, sample=True, decode=False, request_id="f0"),
            self._alloc_row(backend, [10], table, sample=True, decode=False, request_id="p1"),
        ]
        backend.execute_batch(rows)
        self.assertEqual([forked.token_count, table.token_count], [5, 4])

    @torch.inference_mode()
    def test_single_file_checkpoint_restores_tied_embeddings_and_auto_dtype(self):
        reference = self.reference_model(tied=True).to(torch.bfloat16)
        reference.save_pretrained(self.path)
        self.assertTrue((self.path / "model.safetensors").is_file())
        model = self.load_backend(dtype="auto").model
        self.assertEqual(model.dtype, torch.bfloat16)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        torch.testing.assert_close(model.lm_head.weight, reference.lm_head.weight)

    def test_missing_weight_fails_at_load_time(self):
        reference = self.reference_model()
        reference.config.save_pretrained(self.path)
        tensors = reference.state_dict()
        del tensors["model.layers.0.self_attn.q_proj.weight"]
        save_file(tensors, self.path / "model.safetensors")
        with self.assertRaisesRegex(ValueError, "Missing Qwen3 checkpoint weights"):
            self.load_backend()

    @torch.inference_mode()
    def test_flash_attention_4_uses_cute_without_transformers_registration(self):
        reference = self.reference_model()
        reference.save_pretrained(self.path)
        checkpoint = SafetensorsCheckpoint.find(str(self.path), None)
        calls = []

        def dense(q, k, v, *, softmax_scale, causal):
            self.assertTrue(causal)
            groups = q.size(2) // k.size(2)
            query_positions = torch.arange(k.size(1) - q.size(1), k.size(1))
            allowed = torch.arange(k.size(1)) <= query_positions[:, None]
            result = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.repeat_interleave(groups, dim=2).transpose(1, 2),
                v.repeat_interleave(groups, dim=2).transpose(1, 2),
                attn_mask=allowed, scale=softmax_scale,
            )
            return result.transpose(1, 2), None

        def flash_dense(q, k, v, **kwargs):
            calls.append("dense")
            return dense(q, k, v, **kwargs)

        def flash_varlen(q, k, v, *, cu_seqlens_q, cu_seqlens_k,
                         max_seqlen_q, max_seqlen_k, **kwargs):
            calls.append("varlen")
            self.assertEqual(cu_seqlens_q.dtype, torch.int32)
            self.assertEqual(cu_seqlens_k.dtype, torch.int32)
            outputs = []
            for qs, qe, ks, ke in zip(cu_seqlens_q[:-1], cu_seqlens_q[1:],
                                      cu_seqlens_k[:-1], cu_seqlens_k[1:]):
                self.assertLessEqual(qe - qs, max_seqlen_q)
                self.assertLessEqual(ke - ks, max_seqlen_k)
                output, _ = dense(q[None, qs:qe], k[None, ks:ke], v[None, ks:ke], **kwargs)
                outputs.append(output.squeeze(0))
            return torch.cat(outputs), None

        cute = SimpleNamespace(flash_attn_func=flash_dense, flash_attn_varlen_func=flash_varlen)
        config = Qwen3Config.from_pretrained(self.path)
        with patch.dict(sys.modules, {"flash_attn.cute": cute}):
            # The native path must work even when the HF registry only provides SDPA.
            with patch("tinyllm.model_executor.models.qwen3.ALL_ATTENTION_FUNCTIONS", {"sdpa": None}):
                model = load_qwen3(config, checkpoint, torch.device("cpu"), torch.float32,
                                   "flash_attention_4").eval()
                ids = torch.tensor([[2, 3, 4], [5, 6, 7]])
                torch.testing.assert_close(model(input_ids=ids).logits, reference(input_ids=ids).logits)

                mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
                positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
                inputs = dict(input_ids=ids, attention_mask=mask, position_ids=positions)
                actual = model(**inputs)
                expected = reference(**inputs)
                torch.testing.assert_close(actual.logits[mask.bool()], expected.logits[mask.bool()])

                inputs = dict(
                    input_ids=torch.tensor([[8, 9], [10, 0]]),
                    attention_mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 1, 0]]),
                    position_ids=torch.tensor([[3, 4], [2, 0]]),
                )
                actual_next = model(**inputs, past_key_values=actual.past_key_values)
                expected_next = reference(**inputs, past_key_values=expected.past_key_values)
                valid = inputs["attention_mask"][:, -2:].bool()
                torch.testing.assert_close(actual_next.logits[valid], expected_next.logits[valid])

        self.assertEqual(calls, ["dense"] * 2 + ["varlen"] * 4)

    @torch.inference_mode()
    def test_linear_base_quant_config_prefixes_and_post_load_hooks(self):
        from tinyllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from tinyllm.quantization import QuantizationConfig

        reference = self.reference_model()
        reference.save_pretrained(self.path)
        config = Qwen3Config.from_pretrained(self.path)
        checkpoint = SafetensorsCheckpoint.find(str(self.path), None)
        self.assertIsNotNone(checkpoint)

        seen_prefixes: list[str] = []
        processed_prefixes: list[str] = []

        test_case = self

        class RecordingMethod(UnquantizedLinearMethod):
            def process_weights_after_loading(self, layer) -> None:
                test_case.assertFalse(layer.weight.is_meta)
                processed_prefixes.append(layer.prefix)

        recording_method = RecordingMethod()

        class RecordingConfig(QuantizationConfig):
            def get_name(self) -> str:
                return "recording"

            def get_quant_method(self, layer, prefix: str):
                seen_prefixes.append(prefix)
                return recording_method

        model = load_qwen3(
            config,
            checkpoint,
            torch.device("cpu"),
            torch.float32,
            "sdpa",
            quant_config=RecordingConfig(),
        ).eval()

        expected_prefixes = [
            f"model.layers.{idx}.{proj}"
            for idx in range(config.num_hidden_layers)
            for proj in (
                "self_attn.qkv_proj",
                "self_attn.o_proj",
                "mlp.gate_up_proj",
                "mlp.down_proj",
            )
        ]
        self.assertEqual(seen_prefixes, expected_prefixes)
        self.assertEqual(processed_prefixes, expected_prefixes)
        self.assertIsInstance(model.model.layers[0].self_attn.qkv_proj, LinearBase)
        self.assertIsInstance(model.lm_head, torch.nn.Linear)
        self.assertNotIsInstance(model.lm_head, LinearBase)

        ids = torch.tensor([[2, 3, 4], [5, 6, 7]])
        torch.testing.assert_close(model(input_ids=ids).logits, reference(input_ids=ids).logits)

    @torch.inference_mode()
    def test_online_fp8_quantization_converts_transformer_linears_and_keeps_embeddings_dense(self):
        reference = self.reference_model()
        reference.save_pretrained(self.path)

        backend = TorchCausalLMBackend(
            str(self.path),
            device="cpu",
            dtype="bfloat16",
            quantization="fp8",
            max_num_seqs=2,
            max_model_len=16,
            kv_block_size=4,
        )
        self.addCleanup(backend.release_kv_cache_storage)
        model = backend.model

        self.assertEqual(backend.quantization, "fp8")
        self.assertEqual(model.dtype, torch.bfloat16)
        self.assertEqual(model.model.embed_tokens.weight.dtype, torch.bfloat16)
        self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
        self.assertEqual(model.model.norm.weight.dtype, torch.bfloat16)

        for layer_idx, layer in enumerate(model.model.layers):
            self.assertEqual(layer.input_layernorm.weight.dtype, torch.bfloat16)
            self.assertEqual(layer.post_attention_layernorm.weight.dtype, torch.bfloat16)
            for proj in (
                layer.self_attn.qkv_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_up_proj,
                layer.mlp.down_proj,
            ):
                self.assertEqual(proj.weight.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(proj.weight.shape), (proj.in_features, proj.out_features))
                self.assertEqual(proj.weight.stride(), (1, proj.in_features))
                self.assertEqual(proj.weight_scale.dtype, torch.float32)
                self.assertEqual(tuple(proj.weight_scale.shape), (1, proj.out_features))

            ref_attn = reference.model.layers[layer_idx].self_attn
            expected_qkv = torch.cat(
                (ref_attn.q_proj.weight, ref_attn.k_proj.weight, ref_attn.v_proj.weight)
            ).to(torch.float32)
            actual_qkv = (
                layer.self_attn.qkv_proj.weight.float() * layer.self_attn.qkv_proj.weight_scale
            ).t()
            cosine = torch.nn.functional.cosine_similarity(
                actual_qkv.flatten(), expected_qkv.flatten(), dim=0
            )
            self.assertGreater(float(cosine), 0.995)

    @torch.inference_mode()
    def test_fp8_kv_cache_cpu_generation_runs_cleanly(self):
        from tinyllm.config import EngineConfig
        from tinyllm.engine import LLMEngine

        reference = self.reference_model()
        reference.save_pretrained(self.path)

        backend = TorchCausalLMBackend(
            str(self.path),
            device="cpu",
            dtype="bfloat16",
            kv_cache_dtype="fp8",
            max_num_seqs=2,
            max_model_len=16,
            kv_block_size=4,
        )
        self.assertEqual(backend.kv_cache.dtype, torch.float8_e4m3fn)
        self.assertTrue(backend.kv_cache.is_fp8)

        engine = LLMEngine(
            backend,
            EngineConfig(
                max_num_seqs=2,
                max_model_len=16,
                max_num_batched_tokens=16,
                prefill_chunk_size=8,
                async_scheduling=False,
            ),
        )
        try:
            req = engine.generate("hello", max_tokens=3)
            self.assertGreaterEqual(len(req.output_tokens), 1)
            self.assertLessEqual(len(req.output_tokens), 3)
        finally:
            engine.shutdown()
