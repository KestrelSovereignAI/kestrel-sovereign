"""Partition collected pytest nodes and verify complete, disjoint CI shards."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# Independent check against pytest's -m selection, including markers added
# from the resolved fixture graph by tests/conftest.py.
INTEGRATION_EXCLUSIONS = frozenset({
    'native_postgres', 'docker_mcp', 'mcp_integration', 'cloud_resource', 'bench',
})


def shard_for_node(nodeid: str, count: int) -> int:
    if not isinstance(nodeid, str) or not nodeid or type(count) is not int or count < 1:
        raise ValueError('A node ID and positive shard count are required')
    digest = hashlib.sha256(nodeid.encode('utf-8', 'surrogatepass')).digest()
    return int.from_bytes(digest, 'big') % count + 1


def _assignment(nodeid, count, *, by_file):
    return shard_for_node(nodeid.partition('::')[0] if by_file else nodeid, count)


def _same_node_membership(first, second):
    return len(first) == len(second) and set(first) == set(second)


def _valid_worker(worker) -> bool:
    return isinstance(worker, str) and bool(worker) and all(c.isalnum() or c in '_-' for c in worker)


def pytest_addoption(parser):
    group = parser.getgroup('CI sharding')
    group.addoption('--unit-shard', type=int, default=None)
    group.addoption('--integration-shard', type=int, default=None)
    group.addoption('--unit-shard-count', '--shard-count', dest='shard_count', type=int)
    group.addoption('--unit-shard-manifests', '--shard-manifests', dest='shard_manifests')
    group.addoption('--integration-revision')


def pytest_configure(config):
    unit = config.getoption('unit_shard')
    integration = config.getoption('integration_shard')
    count = config.getoption('shard_count')
    directory = config.getoption('shard_manifests')
    revision = config.getoption('integration_revision')
    if all(v is None for v in (unit, integration, count, directory, revision)):
        return
    import pytest

    by_file = integration is not None
    if by_file and (unit is not None or not revision or config.getoption('collectonly')
                    or getattr(config.option, 'numprocesses', None)):
        raise pytest.UsageError('Integration sharding requires a revision and one executing pytest process')
    if not by_file and revision is not None:
        raise pytest.UsageError('Only integration shards accept --integration-revision')
    index = integration if by_file else unit
    if (type(index) is not int or type(count) is not int
            or not 1 <= index <= count or not directory):
        tier = 'integration' if by_file else 'unit'
        raise pytest.UsageError(f'Supply a valid {tier} shard, count and manifest directory together')
    # Unit selection precedes all filtering. Integration waits for native_pg
    # classification and pytest's marker selection before assigning files.
    pytest.hookimpl(tryfirst=not by_file, trylast=by_file)(_Shard.pytest_collection_modifyitems)
    pytest.hookimpl(wrapper=True, tryfirst=True)(_Shard.pytest_runtestloop)
    config.pluginmanager.register(_Shard(index, count, directory, revision), 'ci-shard-collection')


class _Shard:
    def __init__(self, index, count, directory, revision):
        self.index = index
        self.count = count
        self.directory = Path(directory)
        self.revision = revision
        self.by_file = revision is not None
        self.all_nodeids = []
        self.raw_items = []
        self.outcomes = []

    def pytest_itemcollected(self, item):
        # Collector events precede selection hooks, including late wrappers.
        if self.by_file:
            self.raw_items.append(item)
        else:
            self.all_nodeids.append(item.nodeid)

    def _owns(self, nodeid):
        return _assignment(nodeid, self.count, by_file=self.by_file) == self.index

    def pytest_collection_modifyitems(self, config, items):
        selected, deselected = [], []
        for item in items:
            (selected if self._owns(item.nodeid) else deselected).append(item)
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected

    def pytest_runtest_logreport(self, report):
        # A setup skip has no call phase. Failures already fail the job.
        if not self.by_file:
            return
        import pytest

        # Subtests have their own reports for the same parent node. Only
        # the parent result represents execution of the collected item.
        if isinstance(report, pytest.SubtestReport):
            return
        if report.when == 'call' or (report.when == 'setup' and report.skipped):
            self.outcomes.append([report.nodeid, report.outcome])

    def pytest_runtestloop(self, session):
        # This boundary follows the ENTIRE collection call, including every
        # modification wrapper and collection-finish hook. It also runs in
        # collect-only mode. The xdist controller collects no items itself.
        if self.by_file:
            self.all_nodeids = [
                item.nodeid for item in self.raw_items
                if not any(m.name in INTEGRATION_EXCLUSIONS for m in item.iter_markers())
            ]
            self.raw_items.clear()
        if self.all_nodeids or self.by_file:
            import pytest

            tier = 'Integration' if self.by_file else 'Unit'
            if len(self.all_nodeids) != len(set(self.all_nodeids)):
                raise pytest.UsageError(f'{tier} shard collection contains duplicate node IDs')
            selected = [item.nodeid for item in session.items]
            expected = [node for node in self.all_nodeids if self._owns(node)]
            if not _same_node_membership(selected, expected) or (self.by_file and not selected):
                raise pytest.UsageError(f'{tier} shard final collection changed after assignment')
            worker = getattr(session.config, 'workerinput', {}).get('workerid', 'controller')
            if not _valid_worker(worker):
                raise pytest.UsageError(f'Invalid {tier.lower()} shard worker identity')
            manifest = {'format_version': 1, 'shard': self.index, 'shard_count': self.count, 'worker': worker,
                        'all_nodeids': self.all_nodeids, 'selected_nodeids': selected}
            if self.by_file:
                result = yield
                manifest.update(format_version=2, revision=self.revision, outcomes=self.outcomes)
                self._write(worker, manifest)
                return result
            self._write(worker, manifest)
        return (yield)

    def _write(self, worker, manifest):
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f'shard-{self.index}-{worker}.json'
        with target.open('x', encoding='utf-8') as output:
            json.dump(manifest, output)


def _verify_execution(report, revision):
    if report['revision'] != revision or report['worker'] != 'controller':
        raise ValueError('Integration shard revision or worker mismatch')
    outcomes = report['outcomes']
    if not isinstance(outcomes, list) or any(
        not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str)
        or pair[1] not in ('passed', 'skipped') for pair in outcomes
    ):
        raise ValueError('Invalid integration test outcomes')
    if not outcomes or not _same_node_membership([p[0] for p in outcomes], report['selected_nodeids']):
        raise ValueError('Each selected integration test needs exactly one result')
    return sum(status == 'skipped' for _, status in outcomes)


def verify_manifests(directory: Path, count: int, *, revision: str | None = None) -> dict:
    by_file = revision is not None
    if by_file and not revision:
        raise ValueError('Missing integration revision')
    fields = {'format_version', 'shard', 'shard_count', 'worker', 'all_nodeids', 'selected_nodeids'}
    if by_file:
        fields.update(('revision', 'outcomes'))
    skipped = 0
    tier = 'integration' if by_file else 'unit'
    if type(count) is not int or count < 1:
        raise ValueError('A positive shard count is required')
    files = sorted(directory.glob('*.json'))
    if not files:
        raise ValueError(f'No {tier} shard collection manifests were produced')
    groups = {}
    full = None
    workers = set()
    for path in files:
        report = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(report, dict) or set(report) != fields:
            raise ValueError(f'Invalid shard manifest fields: {path.name}')
        index = report['shard']
        if (type(report['format_version']) is not int or report['format_version'] != (2 if by_file else 1)
                or type(report['shard_count']) is not int or report['shard_count'] != count
                or type(index) is not int or not 1 <= index <= count
                or not _valid_worker(report['worker'])):
            raise ValueError(f'Unexpected {tier} shard assignment: {path.name}')
        original, selected = report['all_nodeids'], report['selected_nodeids']
        if any(not isinstance(nodes, list) or any(not isinstance(n, str) or not n for n in nodes)
               or len(nodes) != len(set(nodes)) for nodes in (original, selected)):
            raise ValueError(f'Invalid or duplicate {tier} shard node IDs: {path.name}')
        if not original:
            raise ValueError(f'The full {tier} collection must not be empty')
        if full is None:
            full = original
        if original != full:
            raise ValueError(f'{tier.title()} shard workers collected different full suites')
        worker_key = (index, report['worker'])
        if worker_key in workers:
            raise ValueError(f'Duplicate {tier} shard worker manifest')
        workers.add(worker_key)
        expected = [node for node in original if _assignment(node, count, by_file=by_file) == index]
        if not _same_node_membership(selected, expected):
            raise ValueError('Shard selection omitted or misassigned collected tests')
        if by_file:
            skipped += _verify_execution(report, revision)
        if index in groups and groups[index] != selected:
            raise ValueError(f"{tier.title()} shard workers collected different final execution orders")
        groups[index] = selected
    if set(groups) != set(range(1, count + 1)):
        raise ValueError(f'Missing {tier} shard collection manifests')
    assigned = [node for index in sorted(groups) for node in groups[index]]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(full):
        raise ValueError(f'{tier.title()} shards must cover every collected test exactly once')
    summary = {'complete': True, 'shard_count': count, 'worker_manifests': len(files),
               'collected_tests': len(full), 'assigned_tests': len(assigned)}
    if by_file:
        summary.update(revision=revision, passed=len(assigned) - skipped, skipped=skipped)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--integration-revision')
    args = parser.parse_args()
    print(json.dumps(verify_manifests(args.verify, args.count, revision=args.integration_revision)))


if __name__ == '__main__':
    main()
