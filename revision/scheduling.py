"""Dependency-aware bounded scheduling; no torch dependency."""
from concurrent.futures import FIRST_COMPLETED, wait
import traceback


def dependencies(runs):
    dense = {r['seed']: r['id'] for r in runs if r['kind'] == 'dense'}
    return {r['id']: ({dense[r['seed']]} if r['kind'] == 'prune' and r['seed'] in dense else set())
            for r in runs}


def schedule(runs, submit, parallelism, report=print):
    """Submit ready runs only; failures block dependent runs, not independent ones.

    Dependencies outside the selected queue are checked by the run executor
    against the exact completed dense artifact, never implicitly added.
    """
    if parallelism < 1:
        raise ValueError('parallelism must be >= 1')
    pending = {r['id']: r for r in runs}
    deps = dependencies(runs)
    succeeded, failed, active, failures = set(), set(), {}, []
    while pending or active:
        for identifier, run in list(pending.items()):
            blocked = deps[identifier] & failed
            if blocked:
                message = f'Dense dependency failed: {sorted(blocked)}'
                failures.append(dict(run=identifier, error=message))
                failed.add(identifier)
                del pending[identifier]
                report(f'Blocked {identifier}: {message}')
                continue
            if len(active) < parallelism and deps[identifier] <= succeeded:
                try:
                    active[submit(run)] = identifier
                    report(f'Scheduled {identifier}; active={len(active)}/{parallelism}')
                except Exception as exc:
                    failed.add(identifier)
                    failures.append(dict(run=identifier, error=str(exc)))
                del pending[identifier]
        if active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                identifier = active.pop(future)
                try:
                    future.result()
                    succeeded.add(identifier)
                except Exception as exc:
                    failed.add(identifier)
                    failures.append(dict(run=identifier, error=str(exc),
                        traceback=''.join(traceback.format_exception(exc))))
                    report(f'Failed {identifier}: {exc}')
        elif pending:
            raise RuntimeError(f'Unresolvable queue dependencies: {sorted(pending)}')
    return failures
