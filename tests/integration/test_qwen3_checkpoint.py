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

from tinyllm.kv_cache import KVBatchCapacityError, PrefixMatch
from tinyllm.model_executor.interfaces import ScheduledRequestInput, BackendBatchOutOfMemory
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

        prefill = backend.prefill_chunk(
            [[2, 3, 4, 5], [6, 7, 8]], [None, None], [None, None], [True, True],
        )
        try:
            self.assertEqual([token for token, _ in prefill],
                             expected.logits[[0, 1], [3, 2]].argmax(dim=-1).tolist())
        finally:
            for _, state in prefill:
                backend.release_state(state)

    def test_dense_prefill_reuses_pages_created_in_inference_mode(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        with torch.inference_mode():
            for layer_idx in range(backend.kv_cache.num_layers):
                backend.kv_cache.layer_pages(layer_idx, required_blocks=1)

        [(_, state)] = backend.prefill_chunk([[2, 3]], [None], [None], [True])
        backend.release_state(state)

    @torch.inference_mode()
    def test_packed_mixed_batch_matches_separate_execution(self):
        reference = self.reference_model()
        reference.save_pretrained(self.path)
        backend = self.load_backend()
        short = [2, 3, 4]
        [(sampled, short_state)] = backend.prefill_chunk([short], [None], [None], [True])
        self.addCleanup(backend.release_state, short_state)

        rows = [
            ScheduledRequestInput([sampled], short_state, None, sample=True, decode=True),
            ScheduledRequestInput([6, 7, 8], None, None, sample=False, decode=False),
        ]
        with patch.object(backend.model, "forward", wraps=backend.model.forward) as forward:
            [(short_token, _, _), (partial_token, long_state, _)] = backend.execute_batch(rows)
            forward.assert_called_once()
            inputs = forward.call_args.kwargs
            self.assertEqual(inputs["input_ids"].tolist(), [sampled, 6, 7, 8])
            self.assertEqual(inputs["position_ids"].tolist(), [3, 0, 1, 2])
            self.assertEqual(inputs["logits_indices"].tolist(), [0])
        self.addCleanup(backend.release_state, long_state)
        self.assertIsNone(partial_token)
        expected = reference(torch.tensor([[*short, sampled]])).logits[0, -1].argmax().item()
        self.assertEqual(short_token, expected)
        self.assertEqual(short_state.token_count, 4)

        [(long_token, _, _)] = backend.execute_batch([
            ScheduledRequestInput([9, 10], long_state, None, sample=True, decode=False),
        ])
        expected = reference(torch.tensor([[6, 7, 8, 9, 10]])).logits[0, -1].argmax().item()
        self.assertEqual(long_token, expected)
        self.assertEqual(long_state.token_count, 5)

    @torch.inference_mode()
    def test_packed_batch_can_compute_chunks_without_sampling(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        rows = [
            ScheduledRequestInput([2, 3, 4], None, None, sample=False, decode=False),
            ScheduledRequestInput([5], None, None, sample=False, decode=False),
        ]
        with patch.object(backend.model.lm_head, "forward", wraps=backend.model.lm_head.forward) as head:
            results = backend.execute_batch(rows)
        for _, state, _ in results:
            self.addCleanup(backend.release_state, state)
        self.assertEqual([token for token, _, _ in results], [None, None])
        self.assertEqual([state.token_count for _, state, _ in results], [3, 1])
        self.assertEqual(head.call_args.args[0].size(0), 0)

    def test_native_backend_uses_all_generation_config_eos_ids(self):
        reference = self.reference_model()
        reference.generation_config.eos_token_id = [1, 3]
        reference.save_pretrained(self.path)
        backend = self.load_backend()
        self.assertEqual(backend.eos_token_id, [1, 3])

        prefilled = backend.prefill_chunk([[2], [2]], [None, None], [None, None], [True, True])
        states = [state for _, state in prefilled]
        for state in states:
            self.addCleanup(backend.release_state, state)
        with patch.object(backend, "_decode_step_paged", return_value=[3, 4]):
            decoded = backend.decode_step([2, 2], states)
        self.assertEqual([(token, done) for token, _, done in decoded], [(3, True), (4, False)])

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
        with store.manager.reserve_batch([(table, 1) for table in tables]) as working:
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
        graph_states, eager_states = [
            [state for _, state in backend.prefill_chunk(prompts, [None] * 4, [None] * 4, [True] * 4)]
            for _ in range(2)
        ]
        for state in graph_states + eager_states:
            self.addCleanup(backend.release_state, state)
        shared = store.manager.fork(graph_states[0].block_table)
        self.addCleanup(store.release, shared)
        shared_prefix = store.gather_layer(shared, 0)
        batches = [(0,), (0, 1), (0, 1, 2, 3), (3, 1, 0), (2, 0, 3), (1,), (0, 2)]
        for step, rows in enumerate(batches):
            with self.subTest(step=step, rows=rows):
                tokens = [5 + step + row for row in rows]
                actual = backend.decode_step(tokens, [graph_states[row] for row in rows])
                with patch.object(backend, "_decode_graph", None):
                    expected = backend.decode_step(tokens, [eager_states[row] for row in rows])
                self.assertEqual(
                    [(token, done) for token, _, done in actual],
                    [(token, done) for token, _, done in expected],
                )
                for graph_state, eager_state in zip(graph_states, eager_states):
                    for layer in range(store.num_layers):
                        torch.testing.assert_close(
                            store.gather_layer(graph_state.block_table, layer),
                            store.gather_layer(eager_state.block_table, layer),
                        )

        self.assertEqual(graph.replays, len(batches))
        self.assertEqual(set(graph._captures), {1, 2, 4})
        self.assertNotEqual(graph_states[0].block_table.block_ids[0], shared.block_ids[0])
        torch.testing.assert_close(store.gather_layer(shared, 0), shared_prefix, rtol=0, atol=0)
        self.assertIn("CUDA Graph replays: 7", backend.attention_summary())

    def test_decode_checks_all_rows_before_extending_any_table(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        outputs = backend.prefill_chunk(
            [[2, 3, 4, 5], [6, 7, 8, 9]], [None, None], [None, None], [True, True],
        )
        tokens, states = zip(*outputs)
        store = backend.kv_cache
        for state in states:
            self.addCleanup(backend.release_state, state)
        held = store.allocate((store.manager.free_blocks - 1) * store.block_size)
        self.addCleanup(store.release, held)

        for paged in (True, False):
            with self.subTest(paged=paged), patch.object(backend, "_paged_decode_enabled", paged):
                with patch.object(backend.model, "forward") as forward:
                    with self.assertRaises(KVBatchCapacityError):
                        backend.decode_step(tokens, states)
                    forward.assert_not_called()
                self.assertEqual([state.token_count for state in states], [4, 4])
                self.assertEqual(store.manager.free_blocks, 1)

    def test_paged_prefill_failure_preserves_prefix_and_existing_state(self):
        self.reference_model().save_pretrained(self.path)
        backend = self.load_backend()
        outputs = backend.prefill_chunk(
            [[2, 3, 4, 5], [6, 7, 8]], [None, None], [None, None], [False, False],
        )
        prefix_state, state = [item[1] for item in outputs]
        self.addCleanup(backend.release_state, prefix_state)
        self.addCleanup(backend.release_state, state)
        store = backend.kv_cache
        match = PrefixMatch(4, store.manager.fork(prefix_state.block_table))
        self.addCleanup(store.release, match.block_table)
        snapshot = store.manager.snapshot()
        preserved = tuple(tensor.clone() for tensor in store.gather_layer(state.block_table, 0))
        kernel = "tinyllm.model_executor.torch_backend.paged_forward.paged_prefill_attention"
        for error, expected in (
            (RuntimeError("forward failed"), RuntimeError),
            (torch.OutOfMemoryError("forward failed"), BackendBatchOutOfMemory),
        ):
            with self.subTest(error=type(error)), patch(kernel, side_effect=error):
                with self.assertRaisesRegex(expected, "forward failed"):
                    backend.prefill_chunk(
                        [[9], [10]], [None, state], [match, None], [True, True],
                        prefill_backend="triton_paged",
                    )
                self.assertEqual(store.manager.snapshot(), snapshot)
                self.assertEqual(match.block_table.token_count, 4)
                self.assertFalse(match.block_table.released)
                self.assertEqual(state.token_count, 3)
                self.assertIsNone(backend._paged_context)
                torch.testing.assert_close(store.gather_layer(state.block_table, 0), preserved)

        outputs = backend.prefill_chunk([[9], [10]], [None, state], [match, None], [True, True])
        self.assertEqual([result.token_count for _, result in outputs], [5, 4])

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
