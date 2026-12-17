"""Run one candidate using stock vLLM 0.28.0; own and clean up only our processes."""
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

from runtime_config import cli_options
from process_lifecycle import (OwnedProcess, Cancellation, TrialCancelled, TrialError,
                               CandidateError, CleanupError, atomic_json, cleanup_processes)

ROOT = Path(__file__).resolve().parent


def server_command(model_path, model_name, candidate, config, port):
    options = dict(config['server'])
    options.update(candidate)
    options['tensor_parallel_size'] = options.pop('tp')
    options.update(host='127.0.0.1', port=port, served_model_name=model_name)
    return [config['runtime']['server_python'], '-m', 'vllm.entrypoints.openai.api_server',
            '--model', model_path, *cli_options(options)]


def run_candidate(candidate, gpu_count, args, result_dir):
    config = args.fixed_config
    cancellation = getattr(args, 'cancellation', None) or Cancellation()
    cancellation.check()
    width = candidate['tp'] * config['server']['pipeline_parallel_size']
    if width > gpu_count or gpu_count % width:
        raise ValueError('GPU count must be divisible by TP × PP')
    ports = list(range(config['runtime']['base_port'],
                       config['runtime']['base_port'] + gpu_count // width))
    if ports[-1] > 65535:
        raise ValueError('Server port exceeds 65535')
    # Never terminate an unrelated server that already owns a requested port.
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    devices = visible.split(',') if visible else [str(i) for i in range(gpu_count)]
    trial = f'{time.time_ns()}-{uuid.uuid4().hex}'
    directory = Path(result_dir).resolve()
    result_path = directory / f'pending-{trial}.json'
    lifecycle_path = directory / f'lifecycle-{trial}.json'
    manifest_path = directory / f'manifest-{trial}.json'
    logs = Path(result_dir).resolve() / 'logs'
    logs.mkdir(exist_ok=True)
    owned, handles = [], []
    result = error = None
    stop_reason = 'startup_failure'
    manifest = {'schema_version': 1, 'trial_id': trial, 'processes': []}
    boot = Path('/proc/sys/kernel/random/boot_id')
    manifest['boot_id'] = boot.read_text().strip() if boot.exists() else None

    def launch(command, role, handle, env=None, port=None, devices=None):
        process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True,
                                   stdin=subprocess.PIPE if role == 'client' else subprocess.DEVNULL)
        item = OwnedProcess(process, role, command, port, devices)
        owned.append(item)
        manifest['processes'] = [p.record() for p in owned]
        atomic_json(manifest_path, manifest)
        return process

    try:
        for i, port in enumerate(ports):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices[i * width:(i + 1) * width]))
            handle = (logs / f'{trial}-{port}.log').open('w')
            handles.append(handle)
            cancellation.check()
            launch(server_command(args.model_path, args.model, candidate, config, port),
                   'server', handle, env, port, env['CUDA_VISIBLE_DEVICES'])
        deadline = time.monotonic() + config['runtime']['startup_timeout']
        pending = set(ports)
        while pending:
            cancellation.check()
            if any(p.process.poll() is not None for p in owned):
                raise RuntimeError(f'vLLM exited during startup; see {logs}/{trial}-*.log')
            if time.monotonic() >= deadline:
                raise TimeoutError(f'vLLM startup timed out; see {logs}/{trial}-*.log')
            for port in list(pending):
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1) as response:
                        if response.status == 200:
                            pending.remove(port)
                except (urllib.error.URLError, TimeoutError):
                    pass
            if pending:
                time.sleep(1)
        for item in owned:
            item.remember_children()
        command = [sys.executable, '-m', 'clients.benchmark_serving',
                   '--config', args.config, '--backend', 'vllm', '--model', args.model,
                   '--tokenizer', args.model_path, '--dataset-path', args.dataset_path,
                   '--dataset-name', args.dataset_name, '--request-rate', str(args.request_rate),
                   '--num-prompts', str(args.num_requests), '--port', ','.join(map(str, ports)),
                   '--save-result', '--disable-tqdm', '--result-file', str(result_path),
                   '--candidate-json', json.dumps(candidate), '--control-stdin']
        if args.pressure_test:
            command.append('--pressure-test')
        cancellation.check()
        handle = (logs / f'{trial}-client.log').open('w')
        handles.append(handle)
        client = launch(command, 'client', handle)
        stop_reason = 'server_failure'
        deadline = time.monotonic() + config['runtime']['benchmark_timeout']
        while client.poll() is None:
            cancellation.check()
            if any(p.process.poll() is not None for p in owned if p.role == 'server'):
                raise TrialError('A vLLM server exited during measurement')
            if time.monotonic() >= deadline:
                stop_reason = 'benchmark_timeout'
                raise TrialError('Benchmark timed out')
            time.sleep(0.05)
        if client.returncode:
            raise TrialError(f'Benchmark client exited with code {client.returncode}')
        result = json.loads(result_path.read_text())
        if (result['completed'] != args.num_requests
                or result.get('request_lifecycle', {}).get('stopped', False)
                or not all(math.isfinite(result[key]) for key in
                           ('request_throughput', 'mean_ttft_ms', 'mean_tpot_ms'))):
            raise TrialError('Incomplete, cancelled or invalid measurement')
        stop_reason = 'completed'
    except BaseException as exc:
        error = exc
        if isinstance(exc, (TrialCancelled, KeyboardInterrupt)):
            stop_reason = 'user_cancelled'
    finally:
        try:
            lifecycle = cleanup_processes(owned, config['runtime'], cancellation)
        finally:
            for handle in handles:
                handle.close()
    if cancellation.count and error is None:
        error = TrialCancelled('Cancelled during cleanup')
        stop_reason = 'user_cancelled'
    lifecycle.update(trial_id=trial, stop_reason=stop_reason,
                     original_error=repr(error) if error else None)
    atomic_json(lifecycle_path, lifecycle)
    if lifecycle['state'] != 'CLEANED':
        raise CleanupError(f'Trial cleanup failed; see {lifecycle_path}') from error
    if error is not None:
        if isinstance(error, (TrialCancelled, KeyboardInterrupt)):
            raise error
        # Only explicit CUDA OOM evidence is safe to teach the feasibility model.
        # Unknown startup/configuration errors stop tuning rather than poisoning RF.
        oom = any('CUDA out of memory' in path.read_text(errors='replace')
                  or 'torch.OutOfMemoryError' in path.read_text(errors='replace')
                  for path in logs.glob(f'{trial}-*.log'))
        if oom:
            raise CandidateError(f'Candidate CUDA OOM; see {logs}/{trial}-*.log') from error
        raise TrialError(f'Trial failed ({stop_reason}); see {logs}/{trial}-*.log') from error
    cancellation.check()
    result['lifecycle'] = lifecycle
    result['commit_state'] = 'committed'
    atomic_json(result_path, result)
    os.replace(result_path, directory / f'vllm-{trial}.json')
    return result
