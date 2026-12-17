"""CPU-only regression checks: python -m unittest discover -s tests -v."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from aiohttp import web
from benchmark_pipeline import server_command
from clients import backend_request_func as backend
from runtime_config import config_id, load_config, tp_choices
from utils import read_historical_data


class ConfigurationTests(unittest.TestCase):
    def test_fixed_settings_and_native_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps({'server': {'pipeline_parallel_size': 2,
                'gpu_memory_utilization': 0.75, 'trust_remote_code': False},
                'benchmark': {'temperature': 0.25, 'seed': 7}}))
            config = load_config(path)
        self.assertEqual(tp_choices(8, config), [1, 2, 4])
        command = server_command('/model with spaces', 'test', {
            'tp': 2, 'enable_chunked_prefill': False, 'enable_prefix_caching': True}, config, 8001)
        self.assertIn('/model with spaces', command)
        self.assertIn('--no-enable-chunked-prefill', command)
        self.assertIn('--enable-prefix-caching', command)
        self.assertIn('--no-trust-remote-code', command)
        self.assertEqual(command[command.index('--gpu-memory-utilization') + 1], '0.75')
        self.assertNotEqual(config_id(config), config_id(load_config()))
        self.assertEqual(load_config()['server']['pipeline_parallel_size'], 1)

    def test_reject_removed_and_tuned_server_options(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            for key in ('scheduler_delay_factor', 'use_v2_block_manager', 'tp', 'max_num_seqs'):
                path.write_text(json.dumps({'server': {key: 1}}))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_history_reads_only_successful_results(self):
        with tempfile.TemporaryDirectory() as directory:
            result = {'tp': 1, 'max_num_seqs': 64, 'max_num_batched_tokens': 1024,
                      'block_size': 16, 'enable_chunked_prefill': 'True',
                      'enable_prefix_caching': 'True', 'disable_custom_all_reduce': 'False',
                      'request_throughput': 2, 'mean_ttft_ms': 3, 'mean_tpot_ms': 4,
                      'commit_state': 'committed',
                      'lifecycle': {'schema_version': 1, 'state': 'CLEANED'}}
            Path(directory, 'vllm-success.json').write_text(json.dumps(result))
            Path(directory, 'failed-vllm-failure.json').write_text('{}')
            Path(directory, 'settings.json').write_text('{}')
            Path(directory, 'vllm-uncommitted.json').write_text('{}')
            x, y = read_historical_data(directory, 2)
            self.assertEqual(y, [[-2, 3]])
            self.assertTrue(x[0]['enable_prefix_caching'])
            self.assertNotIn('scheduler_delay_factor', x[0])


class OptimizerTests(unittest.TestCase):
    def test_candidate_generation_and_v1_constraints(self):
        import numpy as np
        import torch
        from hebo.design_space.design_space import DesignSpace
        from hebo.optimizers.general import GeneralBO
        from hebo.optimizers.util import ensure_hard_constr
        from hebo.acquisitions.acq import get_hard_constr
        from runtime_config import search_parameters, TUNED
        space = DesignSpace().parse(search_parameters(1, 2, 4096))
        opt = GeneralBO(space, num_obj=3, num_hard_constr=2, num_hidden_constr=0,
                        max_sequence_length=12, rand_sample=2, evo_pop=8, evo_iters=2,
                        model_config={'base_model_name': 'gpy', 'space': space,
                                      'num_epochs': 2, 'num_restarts': 1})
        candidate = opt.suggest(1)
        self.assertEqual(set(candidate.columns), set(TUNED))
        candidate['enable_chunked_prefill'] = True
        candidate['enable_prefix_caching'] = True
        candidate['max_num_seqs'] = 64
        candidate['max_num_batched_tokens'] = 1024
        candidate = ensure_hard_constr(candidate, 4096)
        self.assertTrue(candidate.iloc[0]['enable_prefix_caching'])
        self.assertTrue(candidate.iloc[0]['enable_chunked_prefill'])
        x, xe = space.transform(candidate)
        constraints = get_hard_constr(x, 12, 2, torch.zeros((1, 3)), space)
        self.assertTrue((constraints <= 0).all())
        opt.observe(candidate, np.array([[-1., 2., 3.]]))
        second = opt.suggest(1)
        opt.observe(second, np.array([[-2., 3., 4.]]))
        self.assertEqual(opt.suggest(1).shape, (1, 7))


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.payloads = []
        self.mode = 'ok'
        app = web.Application()
        app.router.add_post('/v1/completions', self.completion)
        app.router.add_get('/metrics', self.metrics)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await site.start()
        self.url = f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1/completions'
        self.previous = backend.SAMPLING
        backend.SAMPLING = dict(self.previous, temperature=0.25, top_p=0.8, seed=7, ignore_eos=False)

    async def asyncTearDown(self):
        backend.SAMPLING = self.previous
        await self.runner.cleanup()

    async def metrics(self, request):
        return web.Response(text='vllm:num_requests_waiting{model_name="test"} 2\n'
            'vllm:kv_cache_usage_perc{model_name="test"} 0.5\n'
            'vllm:prefix_cache_queries_total{model_name="test"} 10\n'
            'vllm:prefix_cache_hits_total{model_name="test"} 4\n')

    async def completion(self, request):
        self.payloads.append(await request.json())
        if self.mode == 'error':
            return web.Response(status=400, text='invalid request')
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        # Include empty events and split UTF-8 and SSE frames at arbitrary byte boundaries.
        events = [{'choices': [{'text': ''}]}, {'choices': [{'text': '안녕'}]},
                  {'choices': [{'text': ' world'}]}, {'choices': [], 'usage': {'completion_tokens': 2}}]
        for event in events:
            frame = ('data: ' + json.dumps(event, ensure_ascii=False) + '\n\n').encode()
            for i in range(0, len(frame), 3):
                await response.write(frame[i:i+3])
            await asyncio.sleep(0.005)
        if self.mode != 'truncated':
            await response.write(b'data: [DONE]\n\n')
        await response.write_eof()
        return response

    async def test_stream_and_fixed_sampling(self):
        req = backend.RequestFuncInput('hello', self.url, 1, 2, 'test')
        result = await backend.async_request_vllm(req)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.generated_text, '안녕 world')
        self.assertEqual(len(result.itl), 1)
        self.assertEqual(result.gpu_hit_rate, [0.4])
        payload = self.payloads[0]
        self.assertEqual((payload['temperature'], payload['seed'], payload['top_p']), (0.25, 7, 0.8))
        self.assertFalse(payload['ignore_eos'])
        self.assertNotIn('best_of', payload)

    async def test_http_failure_and_truncated_stream(self):
        req = backend.RequestFuncInput('hello', self.url, 1, 2, 'test')
        self.mode = 'error'
        result = await backend.async_request_vllm(req)
        self.assertFalse(result.success)
        self.assertIn('HTTP 400', result.error)
        self.mode = 'truncated'
        result = await backend.async_request_vllm(req)
        self.assertFalse(result.success)
        self.assertIn('Incomplete', result.error)


if __name__ == '__main__':
    unittest.main()
