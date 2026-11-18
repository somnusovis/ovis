import json
import time
from pathlib import Path

import pytest

from simulation.electronic.core import Config
from simulation.electronic.storage import Store
from simulation.electronic.observation import collect, observe, population_at, text_report
from simulation.electronic.observation import coverage_summary, current_alerts


def audit_sample(at, tick, pid=1, started=10, status='running', heartbeat=None):
    return (at, json.dumps({'tick': tick, 'runtime': {'pid': pid, 'started_at': started,
        'status': status, 'heartbeat': at if heartbeat is None else heartbeat}}))


def test_gap_and_restart_survive_later_healthy_samples():
    rows = [audit_sample(100, 10), audit_sample(400, 2410),
            audit_sample(10865, 2900, pid=2, started=10800),
            audit_sample(11165, 5300, pid=2, started=10800)]
    c = coverage_summary(iter(rows))
    assert c['gap_intervals'] == c['restart_intervals'] == 1
    assert c['unobserved_gap_seconds'] == 10465
    assert c['supported_span_seconds'] == 600
    assert c['current_supported_span_seconds'] == 300
    assert c['incidents'][0]['reasons'] == ['sampling_gap', 'process_changed']


def test_interrupted_vm_progress_uses_ticks_and_cpu_not_wall_gap():
    def sample(at, tick, cpu):
        return (at, json.dumps({'tick': tick, 'runtime': {'pid': 9, 'started_at': 50,
            'status': 'running', 'heartbeat': at, 'host': {'cpu_seconds': cpu}}}))
    c = coverage_summary([sample(100, 1000, 20), sample(400, 1300, 80),
                          sample(86400, 1310, 82), sample(86700, 1610, 142)])
    assert c['gap_intervals'] == 1
    assert c['committed_tick_progress'] == 610
    assert c['verified_cpu_seconds'] == 122
    assert c['observed_sessions'] == 2
    assert c['supported_span_seconds'] == 600


def test_pid_reuse_stall_and_clock_reversal_break_supported_span():
    c = coverage_summary([audit_sample(100, 1), audit_sample(400, 100, started=200),
                          audit_sample(700, 100, started=200), audit_sample(600, 200, started=200)])
    assert c['restart_intervals'] == 1
    assert c['stalled_intervals'] == 1
    assert c['clock_reversals'] == 1
    assert c['supported_span_seconds'] == 0


def test_unhealthy_or_unknown_process_does_not_count_as_supported():
    rows = [audit_sample(100, 1), (400, json.dumps({'error': 'offline'})),
            audit_sample(700, 100), audit_sample(1000, 200, heartbeat=800),
            audit_sample(1300, 300, pid=None)]
    c = coverage_summary(rows)
    assert c['errors'] == 1 and c['nonrunning_samples'] == 2
    assert c['supported_span_seconds'] == 0


def test_stale_saved_report_cannot_appear_healthy():
    report = {'sampled_at': 1000, 'alerts': []}
    assert current_alerts(report, now=1100) == []
    assert 'stale' in current_alerts(report, now=1700)[0]
    assert 'future' in current_alerts(report, now=900)[0]
    assert report['alerts'] == []  # read-only presentation


def advance(store, world, ticks):
    for _ in range(ticks):
        world.step()
    store.save(world)
    store.publish_runtime({'status': 'running', 'heartbeat': time.time()})


def test_historical_population_exactly_matches_committed_world(tmp_path):
    store = Store(tmp_path)
    try:
        world, _ = store.load_or_create(Config(seed=7))
        advance(store, world, 300)
        expected = population_at(tmp_path, 300)
        assert sum(g['count'] for g in expected) == len(world.programs)
        advance(store, world, 400)
        assert population_at(tmp_path, 300) == expected
        with pytest.raises(ValueError, match='not committed'):
            population_at(tmp_path, 701)
    finally:
        store.close()


def test_observation_preserves_world_and_tracks_full_birth_window(tmp_path):
    store = Store(tmp_path)
    try:
        world, _ = store.load_or_create(Config(seed=7))
        advance(store, world, 100)
        baseline = observe(tmp_path)
        advance(store, world, 1000)
        before = world.fingerprint()
        data = observe(tmp_path, baseline)
        expected = store.db.execute('SELECT count(*) FROM ancestry WHERE id>? AND changes>0',
                                    (baseline['last_id'],)).fetchone()[0]
        assert data['mutants_since_baseline']['changed'] == expected > 0
        assert store.load_or_create()[0].fingerprint() == before
        bad = dict(baseline, tick=99999)
        with pytest.raises(ValueError, match='backwards'):
            observe(tmp_path, bad)
    finally:
        store.close()


def test_missing_world_does_not_abort_other_samples_or_hide_failure(tmp_path):
    study = tmp_path / 'study'
    study.mkdir()
    manifest = {'worlds': [{'name': 'good', 'directory': str(tmp_path/'good')},
                           {'name': 'missing', 'directory': str(tmp_path/'missing')}]}
    (study/'manifest.json').write_text(json.dumps(manifest))
    store = Store(tmp_path/'good')
    try:
        world, _ = store.load_or_create()
        advance(store, world, 1)
        report = collect(study)
        assert 'good' in report['worlds']
        assert any('missing' in alert for alert in report['alerts'])
        assert report['coverage']['missing']['errors'] == 1
        assert not report['window_elapsed']
        assert not (tmp_path/'missing').exists()
        assert 'good' in text_report(report)
        manifest['worlds'][0]['name'] = 'renamed'
        (study/'manifest.json').write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match='manifest changed'):
            collect(study)
    finally:
        store.close()


def test_equal_tick_comparison_ignores_wall_clock_age(tmp_path):
    study = tmp_path/'study'
    study.mkdir()
    stores = [Store(tmp_path/'a'), Store(tmp_path/'b')]
    try:
        for i, store in enumerate(stores):
            w, _ = store.load_or_create(Config(seed=7+i))
            advance(store, w, 100*(i+1))
        (study/'manifest.json').write_text(json.dumps({'worlds': [
            {'name': name, 'directory': str(tmp_path/name)} for name in ('a','b')]}))
        report = collect(study)
        assert not report['alerts']
        comp = report['equal_tick_comparison']
        assert comp['tick'] == 100
        assert comp['populations']['b'] == population_at(tmp_path/'b', 100)
        assert '相同 tick 100' in text_report(report)
    finally:
        for store in stores:
            store.close()
