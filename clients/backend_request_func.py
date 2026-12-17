"""OpenAI completion streaming and public Prometheus metrics for vLLM 0.28.0."""
import asyncio
from dataclasses import dataclass, field
import json
import random
import re
import time
from typing import List
from urllib.parse import urlsplit

import aiohttp
from runtime_config import load_config

AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60)
SAMPLING = load_config()['benchmark']


@dataclass
class RequestFuncInput:
    prompt: str
    api_url: str
    prompt_len: int
    output_len: int
    model: str
    best_of: int = 1
    use_beam_search: bool = False


@dataclass
class RequestFuncOutput:
    generated_text: str = ''
    success: bool = False
    latency: float = 0.0
    ttft: float = 0.0
    itl: List[float] = field(default_factory=list)
    prompt_len: int = 0
    gpu_hit_rate: List[float] = field(default_factory=list)
    error: str = ''
    output_tokens: int = 0


def parse_metrics(text):
    values = {}
    for line in text.splitlines():
        match = re.match(r'^(vllm:\w+)(?:\{[^}]*\})?\s+([\d.eE+\-]+)', line)
        if match:
            name, value = match.groups()
            values[name] = values.get(name, 0.0) + float(value)
    queries = values.get('vllm:prefix_cache_queries_total', 0)
    return (values.get('vllm:num_requests_waiting', 0),
            values.get('vllm:kv_cache_usage_perc', 0),
            values.get('vllm:prefix_cache_hits_total', 0) / queries if queries else 0.0)


async def fetch_stats(session, url):
    parts = urlsplit(url)
    async with session.get(f'{parts.scheme}://{parts.netloc}/metrics',
                           timeout=aiohttp.ClientTimeout(total=2)) as response:
        response.raise_for_status()
        return parse_metrics(await response.text())


async def async_request_vllm(request_func_input, pbar=None, **kwargs):
    req = request_func_input
    output = RequestFuncOutput(prompt_len=req.prompt_len)
    try:
        if req.best_of != 1 or req.use_beam_search:
            raise ValueError('SLO streaming benchmark requires best_of=1 and beam search disabled')
        payload = {'model': req.model, 'prompt': req.prompt, 'n': 1,
                   'temperature': SAMPLING['temperature'], 'top_p': SAMPLING['top_p'],
                   'seed': SAMPLING['seed'], 'max_tokens': req.output_len,
                   'ignore_eos': SAMPLING['ignore_eos'], 'stream': True,
                   'stream_options': {'include_usage': True}}
        urls = req.api_url.split(',')
        async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
            url = random.choice(urls)
            if len(urls) > 1:
                stats = await asyncio.gather(*(fetch_stats(session, u) for u in urls), return_exceptions=True)
                available = [(stat[0], stat[1], i) for i, stat in enumerate(stats)
                             if not isinstance(stat, Exception)]
                if available:
                    url = urls[min(available)[2]]
            start = time.perf_counter()
            last = None
            done = False
            async with session.post(url, json=payload) as response:
                if response.status != 200:
                    raise RuntimeError(f'HTTP {response.status}: {(await response.text())[:1000]}')
                # StreamReader iterates complete lines, even across split TCP chunks.
                async for raw in response.content:
                    line = raw.decode('utf-8').strip()
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    if data == '[DONE]':
                        done = True
                        break
                    event = json.loads(data)
                    if 'error' in event:
                        raise RuntimeError(str(event['error']))
                    if event.get('usage'):
                        output.output_tokens = event['usage'].get('completion_tokens', 0)
                    for choice in event.get('choices', []):
                        text = choice.get('text', '')
                        if text:
                            now = time.perf_counter()
                            if last is None:
                                output.ttft = now - start
                            else:
                                output.itl.append(now - last)
                            last = now
                            output.generated_text += text
                # Exclude final usage / DONE events from token latency.
                output.latency = (last - start) if last is not None else 0.0
                output.success = done and last is not None
                if not output.success:
                    output.error = 'Incomplete stream or no generated text'
            stats = await asyncio.gather(*(fetch_stats(session, u) for u in urls), return_exceptions=True)
            output.gpu_hit_rate = [stat[2] for stat in stats if not isinstance(stat, Exception)]
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, RuntimeError) as exc:
        output.error = str(exc)
    finally:
        if pbar:
            pbar.update(1)
    return output


ASYNC_REQUEST_FUNCS = {'vllm': async_request_vllm}
