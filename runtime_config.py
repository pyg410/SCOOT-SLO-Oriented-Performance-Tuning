"""Fixed settings shared by the tuner, server launcher and benchmark client."""
import copy
import hashlib
import json
import math
from pathlib import Path

TUNED = ('tp', 'max_num_seqs', 'max_num_batched_tokens', 'block_size',
         'enable_chunked_prefill', 'enable_prefix_caching', 'disable_custom_all_reduce')
DEFAULTS = {
    'server': {'pipeline_parallel_size': 1, 'gpu_memory_utilization': 0.9,
               'dtype': 'auto', 'trust_remote_code': True, 'enable_log_requests': False,
               'generation_config': 'vllm', 'shutdown_timeout': 30},
    'benchmark': {'seed': 42, 'temperature': 1.0, 'top_p': 1.0, 'ignore_eos': True,
                  'max_concurrent_requests': 64, 'sharegpt_output_len': None,
                  'sonnet_input_len': 550, 'sonnet_output_len': 150, 'sonnet_prefix_len': 200},
    'runtime': {'server_python': 'python', 'base_port': 8000,
                'startup_timeout': 600, 'benchmark_timeout': 3600, 'min_tp': 1,
                'client_drain_timeout': 30, 'server_exit_timeout': 45,
                'group_term_timeout': 10, 'force_kill_wait_timeout': 5,
                'cleanup_verify_timeout': 10},
}


def load_config(path=None):
    config = copy.deepcopy(DEFAULTS)
    supplied = json.loads(Path(path).read_text()) if path else {}
    if not isinstance(supplied, dict) or set(supplied) - set(config):
        raise ValueError('Config sections must be server, benchmark, runtime')
    reserved = set(TUNED) | {'tensor_parallel_size', 'model', 'served_model_name',
                           'host', 'port', 'data_parallel_size', 'config',
                           'scheduler_delay_factor', 'use_v2_block_manager', 'disable_log_requests'}
    for section, values in supplied.items():
        if not isinstance(values, dict):
            raise ValueError(f'{section} must be an object')
        if section == 'server':
            if set(values) & reserved:
                raise ValueError(f'Unsupported or tuner-owned server options: {set(values) & reserved}')
            if any(not key.replace('_', '').isalnum() or '-' in key for key in values):
                raise ValueError('Use snake_case server option names')
        elif set(values) - set(config[section]):
            raise ValueError(f'Unknown {section} settings: {set(values) - set(config[section])}')
        config[section].update(values)
    for section, key in [('server', 'pipeline_parallel_size'), ('runtime', 'base_port'),
                         ('runtime', 'min_tp'), ('benchmark', 'max_concurrent_requests')]:
        value = config[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('startup_timeout', 'benchmark_timeout', 'client_drain_timeout',
                'server_exit_timeout', 'group_term_timeout', 'force_kill_wait_timeout',
                'cleanup_verify_timeout'):
        if (type(config['runtime'][key]) not in (float, int)
                or not math.isfinite(config['runtime'][key]) or config['runtime'][key] <= 0):
            raise ValueError(f'{key} must be positive')
    shutdown = config['server']['shutdown_timeout']
    if type(shutdown) not in (int, float) or not math.isfinite(shutdown) or shutdown <= 0:
        raise ValueError('shutdown_timeout must be positive for graceful shutdown')
    if config['runtime']['server_exit_timeout'] <= shutdown:
        raise ValueError('server_exit_timeout must exceed shutdown_timeout')
    for section, key in [('server', 'trust_remote_code'), ('server', 'enable_log_requests'),
                         ('benchmark', 'ignore_eos')]:
        if type(config[section][key]) is not bool:
            raise ValueError(f'{key} must be a JSON boolean')
    if not 0 < config['server']['gpu_memory_utilization'] <= 1:
        raise ValueError('gpu_memory_utilization must be in (0, 1]')
    if not 0 < config['benchmark']['top_p'] <= 1 or config['benchmark']['temperature'] < 0:
        raise ValueError('Invalid temperature or top_p')
    if not 1 <= config['runtime']['base_port'] <= 65535:
        raise ValueError('Invalid base_port')
    return config


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def cli_options(values):
    args = []
    for key, value in values.items():
        if value is None:
            continue
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            args.append(flag if value else '--no-' + key.replace('_', '-'))
        else:
            args.extend([flag, json.dumps(value) if isinstance(value, (dict, list)) else str(value)])
    return args


def tp_choices(gpu_count, config):
    pp = config['server']['pipeline_parallel_size']
    return [2 ** i for i in range(gpu_count.bit_length())
            if 2 ** i >= config['runtime']['min_tp'] and gpu_count % (pp * 2 ** i) == 0]


def search_parameters(min_tp, max_tp, max_sequence_length):
    return [
        {"name": "tp", "type": "int_exponent", "lb": min_tp, "ub": max_tp, "base": 2},
        {"name": "max_num_seqs", "type": "int_exponent", "lb": 64, "ub": 8192, "base": 2},
        {"name": "max_num_batched_tokens", "type": "pow_int", "lb": 64,
         "ub": max(8192, max_sequence_length * 2), "base": 2},
        {"name": "block_size", "type": "int_exponent", "lb": 8, "ub": 32, "base": 2},
        {"name": "enable_chunked_prefill", "type": "bool"},
        {"name": "enable_prefix_caching", "type": "bool"},
        {"name": "disable_custom_all_reduce", "type": "bool"},
    ]
