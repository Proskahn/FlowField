#!/usr/bin/env python3
"""Stop one old combined Linux campaign, without signalling a shell's group."""

import argparse
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import signal
import sys
import time


METHODS = ('alcmaes', 'furbo', 'qnei', 'scbo', 'sres')
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    started: int
    state: str
    uid: int
    args: tuple
    cwd: Path | None


def read_process(pid):
    try:
        directory = Path('/proc') / str(pid)
        fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        args = tuple(part.decode(errors='replace') for part in
                     (directory / 'cmdline').read_bytes().split(b'\0') if part)
        try:
            cwd = (directory / 'cwd').resolve(strict=True)
        except OSError:
            cwd = None
        return Process(pid, int(fields[1]), int(fields[19]), fields[0],
                       directory.stat().st_uid, args, cwd)
    except (OSError, ValueError, IndexError):
        return None


def snapshot():
    result = {}
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            process = read_process(int(path.name))
            if process is not None:
                result[process.pid] = process
    return result


def campaign_path(value, root=ROOT):
    campaign = Path(value).expanduser().resolve()
    if (campaign.parent != (root / 'runs').resolve()
            or not campaign.name.startswith('p007-p012-constrained-')
            or campaign.name == 'p007-p012-constrained-'):
        raise ValueError('Expected this checkout\'s runs/p007-p012-constrained-<timestamp> directory')
    if not campaign.is_dir():
        raise ValueError(f'Campaign directory does not exist: {campaign}')
    return campaign


def resolve_argument(value, process):
    path = Path(value)
    if not path.is_absolute():
        if process.cwd is None:
            return None
        path = process.cwd / path
    return path.resolve()


def option(args, name):
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return None


def inside(path, parent):
    return path is not None and path != parent and parent in path.parents


def belongs(process, campaign, root=ROOT):
    """Positive identification; a PID file or a matching substring is insufficient."""
    if process.uid != os.getuid() or not process.args:
        return False
    args = process.args
    output = option(args, '--output')
    destination = resolve_argument(output, process) if output else None
    if destination == campaign and any(
            resolve_argument(arg, process) == root / 'scripts/p007_p012_constrained.sh'
            for arg in args[1:] if Path(arg).name == 'p007_p012_constrained.sh'):
        return True
    if (len(args) > 6 and args[1:4] == ('-c', 'flowfield_worker "$@"', 'bash')
            and args[5] in METHODS
            and resolve_argument(args[6], process) == campaign / args[5]):
        return True
    if ('-m' in args and option(args, '-m') == 'flowfield'
            and any(command in args for command in ('optimize', 'benchmark'))
            and (destination == campaign or inside(destination, campaign))):
        return True
    # Recover native solvers/build tools orphaned before this helper was started.
    # A user shell merely visiting the result directory is deliberately excluded.
    names = {Path(arg).name for arg in args[:2]}
    tools = {'checkMesh', 'flowfieldP007Foam', 'flowfieldP012Foam', 'wmake',
             'wmakeLnInclude', 'wmakeLnIncludeAll', 'wmakeScheduler', 'make',
             'g++', 'gcc', 'c++', 'cc', 'cc1plus', 'collect2', 'ld', 'ld.bfd', 'as'}
    return bool(names & tools) and inside(process.cwd, campaign)


def descendants(processes, parents):
    result = dict(parents)
    changed = True
    while changed:
        changed = False
        for process in processes.values():
            parent = result.get(process.ppid)
            live_parent = processes.get(process.ppid)
            if (process.pid not in result and parent is not None and live_parent is not None
                    and live_parent.started == parent.started):
                result[process.pid] = process
                changed = True
    return result


class Target:
    def __init__(self, process):
        self.process = process
        self.fd = None
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            try:
                self.fd = os.pidfd_open(process.pid)
            except ProcessLookupError:
                pass
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EINVAL):
                    raise
        # Recheck after opening the pidfd to reject an intervening PID reuse.
        if not self.alive():
            self.close()

    def alive(self):
        current = read_process(self.process.pid)
        return (current is not None and current.started == self.process.started
                and current.uid == self.process.uid and current.state not in ('Z', 'X'))

    def send(self, signum):
        if not self.alive():
            return
        try:
            if self.fd is not None:
                signal.pidfd_send_signal(self.fd, signum)
            else:
                # Older Python/kernel fallback: verify creation time immediately
                # before each signal; never trust a persisted PID by itself.
                os.kill(self.process.pid, signum)
        except ProcessLookupError:
            pass

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def stop_campaign(campaign, grace):
    processes = snapshot()
    forbidden = {os.getpid()}
    ancestor = processes.get(os.getpid())
    while ancestor is not None and ancestor.ppid not in forbidden:
        forbidden.add(ancestor.ppid)
        ancestor = processes.get(ancestor.ppid)
    hinted = set()
    for path in [Path(str(campaign) + '.pid'),
                 *(campaign / method / 'campaign.pid' for method in METHODS)]:
        try:
            hinted.add(int(path.read_text().strip()))
        except (OSError, ValueError):
            pass
    # Scan as well as reading hints: stale/missing files must not hide an orphan.
    roots = {pid: process for pid, process in processes.items()
             if belongs(process, campaign)}
    if forbidden.intersection(roots):
        raise RuntimeError('Refusing to stop the invoking process or its ancestors')
    stale = hinted - set(roots)
    if stale:
        print('Ignored missing, exited, or unrelated PID hints:', ', '.join(map(str, sorted(stale))))
    if not roots:
        print(f'No matching live campaign processes: {campaign}')
        return 0
    pending = descendants(processes, roots)
    targets = {}
    terminating = False
    try:
        # Freeze coordinators before enumerating again, so they cannot launch the
        # next evaluation while the existing solver descendants are collected.
        ordered = list(roots.values()) + [p for pid, p in pending.items() if pid not in roots]
        deadline = time.monotonic() + 10
        while ordered:
            for process in ordered:
                if process.pid in forbidden or process.uid != os.getuid():
                    raise RuntimeError('Unexpected process outside the campaign ownership boundary')
                target = Target(process)
                targets[process.pid] = target
                target.send(signal.SIGSTOP)
                while target.alive():
                    current = read_process(process.pid)
                    if current is None or current.state in ('T', 't'):
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError('A process did not stop; no termination was attempted')
                    time.sleep(.01)
            processes = snapshot()
            captured = {pid: target.process for pid, target in targets.items()}
            captured.update({pid: p for pid, p in processes.items() if belongs(p, campaign)})
            pending = descendants(processes, captured)
            ordered = [p for pid, p in pending.items() if pid not in targets]
        terminating = True
        for target in targets.values():
            target.send(signal.SIGTERM)
        for target in targets.values():
            target.send(signal.SIGCONT)
        deadline = time.monotonic() + grace
        while any(target.alive() for target in targets.values()) and time.monotonic() < deadline:
            time.sleep(.05)
        for target in targets.values():
            target.send(signal.SIGKILL)
        deadline = time.monotonic() + 2
        while any(target.alive() for target in targets.values()) and time.monotonic() < deadline:
            time.sleep(.05)
        survivors = [pid for pid, target in targets.items() if target.alive()]
        if survivors:
            raise RuntimeError('Processes still present after SIGKILL: ' + ', '.join(map(str, survivors)))
        print(f'Stopped {len(targets)} campaign processes: {campaign}')
        return 0
    finally:
        for target in targets.values():
            if terminating or target.process.state not in ('T', 't'):
                target.send(signal.SIGCONT)
        for target in targets.values():
            target.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', help='Exact old runs/p007-p012-constrained-<timestamp> directory')
    parser.add_argument('--grace-seconds', type=float, default=5)
    args = parser.parse_args(argv)
    if not sys.platform.startswith('linux'):
        parser.error('This helper is for the Linux machine running the campaign')
    if not 0 <= args.grace_seconds <= 30:
        parser.error('--grace-seconds must be between 0 and 30')
    try:
        return stop_campaign(campaign_path(args.campaign), args.grace_seconds)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'Stop failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
