"""Cooperative request stop/drain shared by normal and pressure benchmarks."""
import asyncio
import json
import os
import random
import signal
import sys

from clients.backend_request_func import RequestFuncInput, RequestFuncOutput


async def run_requests(input_requests, request_func, model_id, api_url, request_rate,
                       best_of=1, use_beam_search=False, pbar=None, concurrency=None,
                       drain_timeout=30, control_stdin=False, stop_event=None):
    stop = stop_event if stop_event is not None else asyncio.Event()
    loop = asyncio.get_running_loop()
    outputs = [RequestFuncOutput(prompt_len=req[1], error='not_sent') for req in input_requests]
    tasks = []
    started = set()
    semaphore = asyncio.Semaphore(concurrency) if concurrency else None
    control_buffer = bytearray()
    fd = None
    old_handlers = {}

    def read_control():
        try:
            data = os.read(fd, 4096)
        except OSError:
            data = b''
        if not data:
            stop.set()  # Parent disappeared or explicitly closed the pipe.
            loop.remove_reader(fd)
            return
        control_buffer.extend(data)
        while b'\n' in control_buffer:
            line, _, rest = control_buffer.partition(b'\n')
            control_buffer[:] = rest
            try:
                if json.loads(line).get('action') == 'stop':
                    stop.set()
            except (ValueError, AttributeError):
                stop.set()
        if len(control_buffer) > 4096:
            stop.set()

    async def one(index, request):
        acquired = False
        try:
            if semaphore:
                await semaphore.acquire()
                acquired = True
            if stop.is_set():
                return
            started.add(index)
            prompt, prompt_len, output_len = request
            outputs[index] = await request_func(
                request_func_input=RequestFuncInput(prompt, api_url, prompt_len, output_len,
                                                    model_id, best_of, use_beam_search), pbar=pbar)
        except asyncio.CancelledError:
            outputs[index].error = 'cancelled_in_flight' if index in started else 'not_sent'
        finally:
            if acquired:
                semaphore.release()

    async def produce():
        for i, request in enumerate(input_requests):
            if stop.is_set():
                break
            tasks.append(asyncio.create_task(one(i, request)))
            interval = random.expovariate(request_rate) if request_rate != float('inf') else 0
            if interval:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(0)  # Observe stop even under unlimited offered load.
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                raise result

    producer = waiter = None
    try:
        if control_stdin:
            fd = sys.stdin.fileno()
            loop.add_reader(fd, read_control)
            for sig in (signal.SIGTERM, signal.SIGINT):
                old_handlers[sig] = signal.getsignal(sig)
                loop.add_signal_handler(sig, stop.set)
        producer = asyncio.create_task(produce())
        waiter = asyncio.create_task(stop.wait())
        await asyncio.wait([producer, waiter], return_when=asyncio.FIRST_COMPLETED)
        if stop.is_set():
            for i, task in enumerate(tasks):
                if i not in started:
                    task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(producer), timeout=drain_timeout)
            except asyncio.TimeoutError:
                for task in tasks:
                    task.cancel()
                producer.cancel()
                await asyncio.gather(producer, *tasks, return_exceptions=True)
        else:
            await producer  # Propagate unexpected request-loop errors.
    finally:
        if fd is not None:
            loop.remove_reader(fd)
        for sig, handler in old_handlers.items():
            loop.remove_signal_handler(sig)
            signal.signal(sig, handler)
        if waiter:
            waiter.cancel()
        if producer and not producer.done():
            producer.cancel()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*([producer] if producer else []), *tasks,
                             *([waiter] if waiter else []), return_exceptions=True)
    summary = {'stopped': stop.is_set(), 'requested': len(input_requests),
               'sent': len(started), 'completed': sum(o.success for o in outputs),
               'not_sent': sum(o.error == 'not_sent' for o in outputs),
               'cancelled_in_flight': sum(o.error == 'cancelled_in_flight' for o in outputs),
               'errors': sum(not o.success and o.error not in ('not_sent', 'cancelled_in_flight')
                             for o in outputs)}
    return outputs, summary
