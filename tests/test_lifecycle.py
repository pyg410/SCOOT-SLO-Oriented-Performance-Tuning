"""Real child-process and asynchronous request shutdown regressions; no GPU."""
import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from process_lifecycle import (OwnedProcess, Cancellation, CleanupError, TrialCancelled,
                               TrialError, atomic_json, cleanup_processes)
from runtime_config import load_config
from clients.backend_request_func import RequestFuncOutput
from clients.request_lifecycle import run_requests


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.children = []
        self.config = dict(load_config()['runtime'], client_drain_timeout=.1,
                           server_exit_timeout=.15, group_term_timeout=.1,
                           force_kill_wait_timeout=.5, cleanup_verify_timeout=.2)

    def tearDown(self):
        for owned in self.children:
            try:
                os.killpg(owned.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            owned.process.wait(timeout=2)
            if owned.process.stdout:
                owned.process.stdout.close()
            if owned.process.stdin and not owned.process.stdin.closed:
                owned.process.stdin.close()

    def launch(self, code, role='server'):
        process = subprocess.Popen([sys.executable, '-u', '-c', code], start_new_session=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        owned = OwnedProcess(process, role, ['test'])
        self.children.append(owned)
        self.assertEqual(process.stdout.readline(), b'ready\n')
        process.stderr.close()
        return owned

    def test_normal_exit_never_gets_sigkill(self):
        child = self.launch('import signal,time,sys\nsignal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\nprint("ready")\ntime.sleep(60)')
        report = cleanup_processes([child], self.config, Cancellation())
        self.assertEqual(report['state'], 'CLEANED', report)
        self.assertFalse(report['forced'])
        self.assertEqual([s['signal'] for s in child.signals], ['SIGTERM'])

    def test_only_stubborn_instance_is_killed(self):
        normal = self.launch('import time\nprint("ready")\ntime.sleep(60)')
        stuck = self.launch('import signal,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint("ready")\ntime.sleep(60)')
        unrelated = self.launch('import time\nprint("ready")\ntime.sleep(60)')
        start = time.monotonic()
        report = cleanup_processes([normal, stuck], self.config, Cancellation())
        self.assertEqual(report['state'], 'CLEANED', report)
        self.assertTrue(report['forced'])
        self.assertNotIn('SIGKILL', [s['signal'] for s in normal.signals])
        self.assertIn('SIGKILL', [s['signal'] for s in stuck.signals])
        self.assertIsNone(unrelated.process.poll())
        self.assertLess(time.monotonic() - start, 2)

    def test_client_receives_stop_command(self):
        child = self.launch('import sys,json\nprint("ready")\nassert json.loads(sys.stdin.readline())["action"] == "stop"', 'client')
        report = cleanup_processes([child], self.config, Cancellation())
        self.assertEqual(report['state'], 'CLEANED', report)
        self.assertEqual(child.signals, [])
        self.assertEqual(child.process.returncode, 0)

    def test_identity_failure_does_not_skip_other_cleanup(self):
        bad = self.launch('import time\nprint("ready")\ntime.sleep(60)')
        good = self.launch('import time\nprint("ready")\ntime.sleep(60)')
        with patch.object(bad, 'members', side_effect=CleanupError('identity changed')):
            report = cleanup_processes([bad, good], self.config, Cancellation())
        self.assertEqual(report['state'], 'CLEANUP_FAILED')
        self.assertEqual(bad.signals, [])
        self.assertIsNone(bad.process.poll())
        self.assertIsNotNone(good.process.poll())

    def test_second_signal_skips_grace(self):
        child = self.launch('import signal,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint("ready")\ntime.sleep(60)')
        cancellation = Cancellation()
        cancellation.request()
        cancellation.request()
        config = dict(self.config, server_exit_timeout=20, group_term_timeout=20)
        start = time.monotonic()
        report = cleanup_processes([child], config, cancellation)
        self.assertEqual(report['state'], 'CLEANED', report)
        self.assertLess(time.monotonic() - start, 2)

    def test_worker_can_finish_after_api_parent_exits(self):
        worker = 'import time; print("worker", flush=True); time.sleep(.2)'
        code = ('import subprocess,sys,time\n'
                f'p = subprocess.Popen([sys.executable, "-u", "-c", {worker!r}], stdout=subprocess.PIPE)\n'
                'p.stdout.readline()\nprint("ready")\ntime.sleep(60)')
        parent = self.launch(code)
        report = cleanup_processes([parent], dict(self.config, server_exit_timeout=.5), Cancellation())
        self.assertEqual(report['state'], 'CLEANED', report)
        self.assertFalse(report['forced'])
        self.assertEqual([s['target'] for s in parent.signals], ['leader'])

    def test_handlers_restore(self):
        before = signal.getsignal(signal.SIGTERM)
        with Cancellation() as cancellation:
            os.kill(os.getpid(), signal.SIGTERM)
            with self.assertRaises(TrialCancelled):
                cancellation.check()
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)


class RequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_stop_does_not_send_semaphore_waiters(self):
        stop = asyncio.Event()
        sent = []
        async def request(request_func_input, **kw):
            sent.append(request_func_input.prompt)
            stop.set()
            await asyncio.sleep(.02)
            return RequestFuncOutput(success=True)
        outputs, summary = await run_requests([('hi', 1, 1)] * 100, request,
            'model', 'unused', float('inf'), concurrency=1, stop_event=stop, drain_timeout=.2)
        self.assertEqual(len(sent), 1)
        self.assertEqual(summary['completed'], 1)
        self.assertEqual(summary['not_sent'], 99)
        self.assertTrue(summary['stopped'])

    async def test_in_flight_cancel_is_distinct(self):
        stop = asyncio.Event()
        cleaned = asyncio.Event()
        async def request(**kw):
            stop.set()
            try:
                await asyncio.sleep(60)
            finally:
                cleaned.set()
        _, summary = await run_requests([('hi', 1, 1)], request,
            'model', 'unused', float('inf'), stop_event=stop, drain_timeout=.02)
        self.assertTrue(cleaned.is_set())
        self.assertEqual(summary['cancelled_in_flight'], 1)
        self.assertEqual(summary['errors'], 0)

    async def test_stop_interrupts_long_arrival_sleep(self):
        stop = asyncio.Event()
        async def request(**kw):
            stop.set()
            return RequestFuncOutput(success=True)
        start = time.monotonic()
        _, summary = await run_requests([('hi', 1, 1)] * 2, request,
            'model', 'unused', .00001, stop_event=stop, drain_timeout=.1)
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual(summary['sent'], 1)

    async def test_control_pipe_stop_and_parent_eof(self):
        for command in (True, False):
            read_fd, write_fd = os.pipe()
            writer_open = True
            async def request(**kw):
                nonlocal writer_open
                if writer_open:
                    if command:
                        os.write(write_fd, b'{"action":"stop"}\n')
                    os.close(write_fd)
                    writer_open = False
                await asyncio.sleep(.02)
                return RequestFuncOutput(success=True)
            try:
                with os.fdopen(read_fd) as stream, patch('sys.stdin', stream):
                    _, summary = await run_requests([('hi', 1, 1)] * 10, request,
                        'model', 'unused', float('inf'), concurrency=1,
                        control_stdin=True, drain_timeout=.1)
                self.assertTrue(summary['stopped'])
                self.assertEqual(summary['sent'], 1)
            finally:
                if writer_open:
                    os.close(write_fd)


class CommitTests(unittest.TestCase):
    def test_cleanup_failure_is_not_swallowed_by_objective(self):
        import bo_scoot
        from runtime_config import TUNED
        import pandas as pd
        candidate = pd.DataFrame([{name: 1 for name in TUNED}])
        with patch.object(bo_scoot, 'run_candidate', side_effect=CleanupError('leftover')):
            with self.assertRaises(CleanupError):
                bo_scoot.obj(candidate, 1, '/unused', SimpleNamespace(num_obj=3))

    def test_timeout_is_not_candidate_training_data(self):
        import bo_scoot
        from runtime_config import TUNED
        import pandas as pd
        candidate = pd.DataFrame([{name: 1 for name in TUNED}])
        with patch.object(bo_scoot, 'run_candidate', side_effect=TrialError('timeout')):
            with self.assertRaises(TrialError):
                bo_scoot.obj(candidate, 1, '/unused', SimpleNamespace(num_obj=3))

    def test_deadline_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            atomic_json(path, {'server': {'shutdown_timeout': 50}})
            with self.assertRaisesRegex(ValueError, 'must exceed'):
                load_config(path)

class PipelineTests(unittest.TestCase):
    """Launch real local HTTP children, replacing only vLLM/model work."""
    def run_pipeline(self, directory, mode='normal', cleanup_failed=False):
        import benchmark_pipeline as pipeline
        import socket
        config = load_config()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        config['runtime'].update(base_port=port, startup_timeout=3, benchmark_timeout=.15,
            client_drain_timeout=.2, server_exit_timeout=.3, group_term_timeout=.1,
            force_kill_wait_timeout=.3, cleanup_verify_timeout=.2)
        args = SimpleNamespace(fixed_config=config, cancellation=Cancellation(), config='unused',
            model_path='unused', model='test', dataset_path='unused', dataset_name='test',
            request_rate=1, num_requests=1, pressure_test=False)
        candidate = {'tp': 1, 'max_num_seqs': 64, 'max_num_batched_tokens': 4096,
                     'block_size': 16, 'enable_chunked_prefill': False,
                     'enable_prefix_caching': False, 'disable_custom_all_reduce': False}
        server = '''from http.server import HTTPServer, BaseHTTPRequestHandler
import sys
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
'''
        original_popen = subprocess.Popen
        cleanup = pipeline.cleanup_processes
        def popen(command, **kwargs):
            if 'clients.benchmark_serving' in command:
                result_path = command[command.index('--result-file') + 1]
                if mode == 'normal':
                    data = dict(candidate, completed=1, request_throughput=1,
                                mean_ttft_ms=2, mean_tpot_ms=3)
                    code = 'import json,sys; json.dump(json.loads(sys.argv[2]), open(sys.argv[1],"w"))'
                    command = [sys.executable, '-c', code, result_path, json.dumps(data)]
                else:
                    command = [sys.executable, '-c', 'import sys; sys.stdin.readline()']
                    if mode == 'cancel':
                        args.cancellation.request()
            return original_popen(command, **kwargs)
        def clean(*arguments):
            report = cleanup(*arguments)
            self.assertEqual(report['state'], 'CLEANED', report)
            if cleanup_failed:
                report['state'] = 'CLEANUP_FAILED'
            return report
        with patch.object(pipeline, 'server_command', return_value=[sys.executable, '-c', server, str(port)]), \
             patch.object(pipeline.subprocess, 'Popen', side_effect=popen), \
             patch.object(pipeline, 'cleanup_processes', side_effect=clean):
            return pipeline.run_candidate(candidate, 1, args, directory)

    def test_success_committed_after_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_pipeline(directory)
            self.assertEqual(result['commit_state'], 'committed')
            self.assertEqual(result['lifecycle']['state'], 'CLEANED')
            self.assertEqual(len(list(Path(directory).glob('vllm-*.json'))), 1)
            self.assertFalse(list(Path(directory).glob('pending-*.json')))

    def test_cleanup_failure_leaves_pending_only(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CleanupError):
                self.run_pipeline(directory, cleanup_failed=True)
            self.assertFalse(list(Path(directory).glob('vllm-*.json')))
            self.assertEqual(len(list(Path(directory).glob('pending-*.json'))), 1)

    def test_timeout_and_cancel_cleanup_without_commit(self):
        for mode, exception, reason in [('timeout', TrialError, 'benchmark_timeout'),
                                        ('cancel', TrialCancelled, 'user_cancelled')]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(exception):
                    self.run_pipeline(directory, mode)
                self.assertFalse(list(Path(directory).glob('vllm-*.json')))
                lifecycle = json.loads(next(Path(directory).glob('lifecycle-*.json')).read_text())
                self.assertEqual(lifecycle['state'], 'CLEANED', lifecycle)
                self.assertEqual(lifecycle['stop_reason'], reason)


if __name__ == '__main__':
    unittest.main()
