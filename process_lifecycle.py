"""Bounded shutdown of processes launched by this tuner (no name/port killing)."""
from contextlib import AbstractContextManager
import json
import os
from pathlib import Path
import signal
import socket
import time

import psutil


class CleanupError(RuntimeError):
    pass


class TrialError(RuntimeError):
    """Infrastructure failure: stop tuning, do not train the feasibility model."""


class CandidateError(RuntimeError):
    """Confirmed candidate-specific failure, with cleanup already complete."""


class TrialCancelled(KeyboardInterrupt):
    pass


class Cancellation(AbstractContextManager):
    def __init__(self):
        self.count = 0
        self.previous = {}

    def request(self, *_):
        self.count += 1

    def check(self):
        if self.count:
            raise TrialCancelled('Tuning cancelled')

    def __enter__(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.previous[sig] = signal.signal(sig, self.request)
        return self

    def __exit__(self, *_):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class OwnedProcess:
    def __init__(self, process, role, command, port=None, devices=None):
        self.process = process
        self.pid = process.pid
        self.role = role
        self.command = command
        self.port = port
        self.devices = devices
        self.started = psutil.Process(self.pid).create_time()
        self.known = {self.pid: self.started}
        self.group_gone = False
        self.signals = []

    def remember_children(self):
        try:
            root = psutil.Process(self.pid)
            if root.create_time() != self.started:
                raise CleanupError(f'PID {self.pid} was reused')
            for child in root.children(recursive=True):
                try:
                    self.known[child.pid] = child.create_time()
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass

    def members(self):
        self.remember_children()
        for pid, started in self.known.items():
            try:
                child = psutil.Process(pid)
                if child.create_time() == started and child.status() != psutil.STATUS_ZOMBIE:
                    if os.getpgid(pid) != self.pid or os.getsid(pid) != self.pid:
                        raise CleanupError(f'Owned process {pid} escaped group {self.pid}')
            except (ProcessLookupError, psutil.NoSuchProcess):
                pass
        # Keep the leader unreaped until after taking the snapshot. Detect PID reuse.
        try:
            if psutil.Process(self.pid).create_time() != self.started:
                raise CleanupError(f'PID {self.pid} was reused; refusing to signal it')
        except psutil.NoSuchProcess:
            pass
        members = []
        for proc in psutil.process_iter(['pid', 'create_time', 'status']):
            try:
                if os.getpgid(proc.pid) != self.pid:
                    continue
                if proc.info['status'] == psutil.STATUS_ZOMBIE:
                    continue
                if os.getsid(proc.pid) != self.pid or self.group_gone:
                    raise CleanupError(f'Unverified process group {self.pid}')
                started = proc.info['create_time']
                if proc.pid in self.known and self.known[proc.pid] != started:
                    raise CleanupError(f'PID {proc.pid} was reused')
                if started < self.started:
                    raise CleanupError(f'Unverified group member {proc.pid}')
                self.known[proc.pid] = started
                if proc.info['status'] != psutil.STATUS_ZOMBIE:
                    members.append(proc.pid)
            except (ProcessLookupError, psutil.NoSuchProcess):
                continue
            except (PermissionError, psutil.AccessDenied) as exc:
                # Cannot prove that an inaccessible process is unrelated.
                raise CleanupError(f'Cannot inspect process ownership: {proc.pid}') from exc
        if not members:
            self.group_gone = True
        return members

    def send(self, sig, group=False):
        members = self.members()
        if not members:
            return
        try:
            if group:
                os.killpg(self.pid, sig)
            elif self.pid in members:
                os.kill(self.pid, sig)
            else:
                return
            self.signals.append({'signal': signal.Signals(sig).name,
                                 'target': 'group' if group else 'leader', 'at': time.time()})
        except ProcessLookupError:
            pass

    def record(self):
        return {'pid': self.pid, 'pgid': self.pid, 'session_id': self.pid,
                'started': self.started, 'role': self.role, 'command': self.command,
                'port': self.port, 'devices': self.devices,
                'known_processes': self.known, 'signals': self.signals,
                'returncode': self.process.returncode}


def cleanup_processes(owned, config, cancellation):
    """All instances share a deadline for each phase; every error is retained."""
    report = {'schema_version': 1, 'state': 'CLEANUP_FAILED', 'forced': False,
              'gpu_check': 'unavailable', 'errors': [], 'phases': [], 'ports': {}}
    blocked = set()

    def remaining(items):
        live = []
        for item in items:
            if item.pid in blocked:
                continue
            try:
                members = item.members()
                item.process.poll()  # Reap direct children, without blocking.
                if members:
                    live.append(item)
            except (OSError, psutil.Error, CleanupError) as exc:
                blocked.add(item.pid)
                report['errors'].append(str(exc))
        return live

    def send(items, sig, group=False):
        for item in remaining(items):
            try:
                item.send(sig, group)
            except (OSError, psutil.Error, CleanupError) as exc:
                blocked.add(item.pid)
                report['errors'].append(str(exc))

    def wait_phase(name, items, seconds, interruptible=True):
        started = time.monotonic()
        deadline = started + seconds
        while remaining(items):
            if time.monotonic() >= deadline or (interruptible and cancellation.count > 1):
                break
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        report['phases'].append({'name': name, 'seconds': time.monotonic() - started})

    clients = [p for p in owned if p.role == 'client']
    servers = [p for p in owned if p.role == 'server']
    for item in remaining(clients):
        try:
            # One short write to an empty control pipe cannot fill the pipe.
            item.process.stdin.write(b'{"action":"stop"}\n')
            item.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError, AttributeError):
            send([item], signal.SIGTERM)
    wait_phase('CLIENT_DRAINING', clients, config['client_drain_timeout'])
    send(servers, signal.SIGTERM)
    send(clients, signal.SIGTERM)
    wait_phase('SERVER_DRAINING', owned, config['server_exit_timeout'])
    send(owned, signal.SIGTERM, group=True)
    wait_phase('GROUP_TERMINATING', owned, config['group_term_timeout'])
    if remaining(owned):
        report['forced'] = True
        send(owned, signal.SIGKILL, group=True)
    wait_phase('FORCE_KILLING', owned, config['force_kill_wait_timeout'], interruptible=False)

    started = time.monotonic()
    deadline = started + config['cleanup_verify_timeout']
    while True:
        live = remaining(owned)
        ports_ok = True
        for item in servers:
            if item.port is None:
                continue
            try:
                with socket.socket() as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(('127.0.0.1', item.port))
                report['ports'][str(item.port)] = 'free'
            except OSError:
                report['ports'][str(item.port)] = 'occupied'
                ports_ok = False
        if not live and ports_ok or time.monotonic() >= deadline:
            break
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    report['phases'].append({'name': 'VERIFYING', 'seconds': time.monotonic() - started})
    report['remaining_pids'] = [p.pid for p in live] + sorted(blocked)
    for item in owned:
        item.process.poll()
        if item.process.stdin:
            try:
                item.process.stdin.close()
            except OSError as exc:
                report['errors'].append(str(exc))
    report['processes'] = [p.record() for p in owned]
    if (not live and not blocked and ports_ok and not report['errors']
            and all(p.process.returncode is not None for p in owned)):
        report['state'] = 'CLEANED'
    return report
