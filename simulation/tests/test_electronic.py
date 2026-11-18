"""Behavioral contracts for the electronic substrate and durable service."""
from dataclasses import replace
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from simulation.electronic.core import Config, Op, World
from simulation.electronic.runtime import Runtime, WorldLock
from simulation.electronic.storage import Store


def run(w, n):
    for _ in range(n):
        w.step()


def test_program_must_execute_copy_and_divide_to_reproduce():
    w = World(Config(founders=1))
    p = w.programs[1]
    p.code = [int(Op.READ), int(Op.XOR), int(Op.EMIT), int(Op.RESTART)]
    run(w, 300)
    assert w.total_births == 1
    assert p.successes > 0
    assert w.total_deaths == 0


def test_self_copy_transfers_credit_and_increments_generation():
    w = World(Config(founders=1, mutation_enabled=False))
    run(w, 8)
    children = [p for p in w.programs.values() if p.parent is not None]
    assert children
    assert all(p.generation == 1 and p.code == w.programs[p.parent].code for p in children)
    credit = sum(p.credit for p in w.programs.values())
    assert credit == pytest.approx(w.initial_credits + w.credits_issued - w.credits_spent - w.credits_lost, abs=1e-7)


def test_each_request_only_rewards_one_submission():
    w = World(Config(founders=1))
    p = w.programs[1]
    p.code = [int(Op.EMIT)]
    p.expected = p.register = 7
    w.execute(p)
    issued = w.credits_issued
    w.execute(p)
    assert issued > 0
    assert w.credits_issued == issued
    assert p.successes == 1


def test_extinction_is_terminal_without_automatic_reseeding():
    w = World(Config(founders=1))
    p = w.programs[1]
    p.code = [int(Op.NOP)]
    p.credit = 0.01
    w.step()
    assert not w.programs
    run(w, 20)
    assert not w.programs
    assert w.total_births == w.total_deaths == 1
    assert len([e for e in w.pending if e.kind == "EXTINCTION"]) == 1


@pytest.mark.parametrize("seed", [1, 17, 20260928])
def test_finite_resource_ledger_and_heritable_variation(seed):
    w = World(Config(seed=seed, max_population=48, memory_words=650, cpu_slots=256))
    for _ in range(500):
        w.step()
        assert w.used_memory <= w.config.memory_words
        assert len(w.programs) <= w.config.max_population
        assert w.last_slots <= w.config.cpu_slots
        assert all(0 <= b <= w.config.bank_capacity for b in w.banks)
        assert all(p.credit > 0 for p in w.programs.values())
        w.drain_events()
    assert w.total_births > w.config.founders
    assert w.mutated_births > 0
    assert w.max_generation > 1
    assert sum(p.credit for p in w.programs.values()) == pytest.approx(
        w.initial_credits+w.credits_issued-w.credits_spent-w.credits_lost, abs=1e-5)


def test_mutation_off_is_a_real_control():
    w = World(Config(mutation_enabled=False))
    run(w, 300)
    assert w.descendant_births > 0
    assert w.mutated_births == 0
    assert len({p.genotype for p in w.programs.values()}) == 1


def test_snapshot_captures_instruction_pointer_copy_buffer_and_rng():
    a = World()
    run(a, 17)
    assert any(p.buffer is not None for p in a.programs.values())
    b = World.restore(json.loads(json.dumps(a.snapshot())))
    for _ in range(200):
        a.step()
        b.step()
        assert a.fingerprint() == b.fingerprint()


def test_database_restart_in_another_process_matches_continuous(tmp_path):
    store = Store(tmp_path)
    a, _ = store.load_or_create()
    run(a, 47)
    store.save(a)
    store.close()
    run(a, 91)
    code = "from simulation.electronic.storage import Store; import sys; s=Store(sys.argv[1]); w,_=s.load_or_create(); [w.step() for _ in range(91)]; print(w.fingerprint()); s.close()"
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == a.fingerprint()


def test_uncommitted_state_is_not_persisted_and_history_does_not_duplicate(tmp_path):
    store = Store(tmp_path)
    w, _ = store.load_or_create()
    run(w, 40)
    store.save(w)
    digest = w.fingerprint()
    run(w, 17)
    store.close()
    store = Store(tmp_path)
    b, resumed = store.load_or_create()
    assert resumed and b.tick == 40 and b.fingerprint() == digest
    store.save(b)
    count = store.db.execute("SELECT count(*) FROM events").fetchone()[0]
    assert count == b.event_seq
    assert store.db.execute("SELECT count(*) FROM ancestry").fetchone()[0] == b.total_births
    store.close()


def test_checkpoint_corruption_fails_instead_of_reseeding(tmp_path):
    store = Store(tmp_path)
    store.load_or_create()
    with store.db:
        store.db.execute("UPDATE checkpoints SET fingerprint='corrupt'")
    with pytest.raises(ValueError, match="checksum"):
        store.load_or_create()
    store.close()


def test_config_mismatch_cannot_silently_change_existing_world(tmp_path):
    s = Store(tmp_path)
    s.load_or_create()
    with pytest.raises(ValueError, match="configuration differs"):
        s.load_or_create(Config(seed=7))
    s.close()


def test_exclusive_ownership_released_on_close(tmp_path):
    a = WorldLock(tmp_path)
    with pytest.raises(RuntimeError, match="already open"):
        WorldLock(tmp_path)
    a.close()
    b = WorldLock(tmp_path)
    b.close()


def test_pause_export_resume_preserves_world_and_ancestry(tmp_path):
    import zipfile
    r = Runtime(tmp_path, paused=True)
    run(r.world, 100)
    r.control("pause")
    digest = r.world.fingerprint()
    exported = r.export()
    with zipfile.ZipFile(exported) as archive:
        import hashlib
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["fingerprint"] == digest
        assert hashlib.sha256(archive.read('world.sqlite3')).hexdigest() == manifest['database_sha256']
        archive.extract("world.sqlite3", tmp_path / "imported")
    r.close()
    r2 = Runtime(tmp_path / "imported", paused=True)
    assert r2.world.fingerprint() == digest
    assert r2.store.individual(13)["parent"] is not None
    r2.close()


def test_guard_pauses_without_killing_population(tmp_path):
    r = Runtime(tmp_path, paused=True, rss_limit_mb=0)
    before = r.world.fingerprint()
    assert not r.guard()
    assert r.status == "guarded"
    assert r.world.fingerprint() == before
    with pytest.raises(ValueError):
        r.control("resume")
    r.close()


def test_terminal_reader_and_control_inbox(tmp_path):
    from simulation.electronic.tui import Reader, render, request, display_width
    # The full legacy suite loads Torch into this pytest process. This test
    # concerns the control inbox, not the isolated service's 256 MB RSS guard.
    r = Runtime(tmp_path, paused=True, rss_limit_mb=8192)
    reader = Reader(tmp_path)
    try:
        data = reader.read()
        assert data['metrics']['alive'] == 12
        for page in range(1, 10):
            frame = render(data, width=100, height=30, page=page)
            assert len(frame.splitlines()) == 30
            assert all(display_width(line) == 100 for line in frame.splitlines())
            assert 'OVIS' in frame
        rid = request(tmp_path, 'resume')
        requests = r.store.requests()
        assert requests == [(rid, 'resume', 'null')]
        r.control(requests[0][1], json.loads(requests[0][2]))
        r.store.finish_request(rid, 'done', 'resumed')
        assert reader.read()['runtime']['status'] == 'running'
        assert r.world.tick == 0
    finally:
        reader.close()
        r.close()


@pytest.mark.parametrize("kwargs", [dict(mutation_rate=float('nan')), dict(cpu_slots=0), dict(founders=1000), dict(initial_credit=101)])
def test_invalid_world_configs_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_crashed_writer_recovers_only_committed_state(tmp_path):
    code = '''from simulation.electronic.storage import Store
import os,sys
s=Store(sys.argv[1]); w,_=s.load_or_create()
for _ in range(41): w.step()
s.save(w)
for _ in range(6): w.step()
os._exit(23)
'''
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path)])
    assert result.returncode == 23
    s = Store(tmp_path)
    recovered, _ = s.load_or_create()
    expected = World()
    run(expected, 41)
    assert recovered.fingerprint() == expected.fingerprint()
    assert s.db.execute('SELECT count(*) FROM events').fetchone()[0] == recovered.event_seq
    s.close()


def test_restart_cancels_old_pending_operator_requests(tmp_path):
    r = Runtime(tmp_path, paused=True)
    with r.store.db:
        r.store.db.execute("INSERT INTO requests(action,value) VALUES ('resume','null')")
    r.close()
    resumed = Runtime(tmp_path, paused=True)
    assert resumed.status == 'paused'
    assert resumed.store.requests() == []
    assert resumed.store.db.execute('SELECT status FROM requests').fetchone()[0] == 'cancelled'
    resumed.close()


def test_terminal_scroll_reaches_long_program_tail():
    from simulation.electronic.tui import render
    w = World(Config(founders=1))
    w.programs[1].code = [int(Op.NOP)]*47+[int(Op.DIVIDE)]
    data = {'snapshot':w.snapshot(), 'metrics':w.metrics(), 'runtime':{},
            'history':[w.metrics()], 'lineage':[], 'fingerprint':w.fingerprint()}
    top = render(data,width=80,height=24,page=2,offset=0)
    tail = render(data,width=80,height=24,page=2,offset=100)
    assert '47  分裂' not in top
    assert '47  分裂' in tail


def test_export_refuses_excess_staging_without_losing_checkpoint(tmp_path):
    r = Runtime(tmp_path, paused=True, disk_limit_mb=0)
    before = r.world.fingerprint()
    with pytest.raises(ValueError, match='配额'):
        r.export()
    assert not (tmp_path/'experiment-export.zip').exists()
    assert r.world.fingerprint() == before
    restored, _ = r.store.load_or_create()
    assert restored.fingerprint() == before
    r.close()


def test_heredity_evidence_counts_parents_and_censored_lifetimes(tmp_path):
    from simulation.electronic.tui import Reader, render
    s = Store(tmp_path)
    world, _ = s.load_or_create()
    before = world.fingerprint()
    # A changed parent has two identical children. Count one parent, not two
    # inheritance successes. A living childless mutant is an incomplete life.
    rows = [
        (100, 1, 1, 1, 5, 'a', '[1,2,3,4]', 1, 2),
        (101, 100, 2, 2, 6, 'a', '[1,2,3,4]', 0, 0),
        (102, 100, 2, 3, None, 'a', '[1,2,3,4]', 0, 0),
        (103, 1, 1, 4, 7, 'b', '[1,2,3,5]', 1, 0),
        (104, 1, 1, 5, None, 'c', '[1,2,3,6]', 1, 0),
    ]
    with s.db:
        s.db.executemany('INSERT INTO ancestry VALUES (?,?,?,?,?,?,?,?,?)', rows)
    reader = Reader(tmp_path)
    try:
        data = reader.read(page=6)
        e = data['evidence']
        assert (e['changed'], e['reproducing'], e['retained'], e['alive_without_children']) == (3, 1, 1, 1)
        assert e['examples'] == [(100, 101)]
        assert '生命周期尚未结束' in render(data, page=6)
        assert s.load_or_create()[0].fingerprint() == before
        # Very old mutations must not leak into the bounded cohort denominator.
        with s.db:
            s.db.executemany('INSERT INTO ancestry VALUES (?,?,?,?,?,?,?,?,?)',
                [(i, 1, 1, 10, None, 'a', '[1,2,3,4]', 0, 0) for i in range(200, 2248)])
        e = reader.read(page=6)['evidence']
        assert e['size'] == 2048 and e['changed'] == 0
    finally:
        reader.close()
        s.close()


def test_observer_loads_real_parent_and_contiguous_ancestor_path(tmp_path, capsys):
    from simulation.electronic.tui import Reader, watch
    s = Store(tmp_path)
    w, _ = s.load_or_create()
    run(w, 400)
    s.save(w)
    reader = Reader(tmp_path)
    try:
        p = max(w.programs.values(), key=lambda p: p.generation)
        data = reader.read(page=2, selected=p.id)
        assert data['ancestor']['id'] == p.parent
        assert data['ancestor']['code'] == s.individual(p.parent)['code']
        path = reader.read(page=3, selected=p.id)['ancestor_path']
        assert path[0]['id'] == p.id
        assert all(a['parent'] == b['id'] for a, b in zip(path, path[1:]))
        first = next(iter(w.programs.values()))
        if first.parent is not None:
            watch(tmp_path, once=True, page=2)
            assert f'亲代 #{first.parent}' in capsys.readouterr().out
    finally:
        reader.close()
        s.close()


def test_sequence_alignment_exposes_deletions_without_shift_cascade():
    from simulation.electronic.tui import aligned_changes
    parent = [int(Op.READ), int(Op.XOR), int(Op.EMIT), int(Op.COPY)]
    assert aligned_changes(parent, parent[:1] + parent[2:]) == [
        '删除 亲代[1:2] 异或 → 子代[1:1] （空）']
    assert aligned_changes(parent, parent) == []


def test_chinese_terminal_cell_width_and_truncation():
    from simulation.electronic.tui import display_width, fit_line
    assert display_width('电子A') == 5
    assert fit_line('电子生命', 7) == '电子生 '
    assert display_width(fit_line('电子生命', 7)) == 7


def test_runtime_publishes_custom_dedicated_vm_limits(tmp_path):
    r = Runtime(tmp_path, paused=True, rss_limit_mb=768, disk_limit_mb=8192)
    try:
        assert r.host['rss_limit_mb'] == 768
        assert r.host['disk_limit_mb'] == 8192
        assert r.host['cpu_seconds'] >= 0
        r.publish()
        published = json.loads(r.store.db.execute(
            "SELECT value FROM metadata WHERE key='runtime'").fetchone()[0])
        assert published['started_tick'] == r.world.tick
        assert published['boot_id']
    finally:
        r.close()


def test_common_substrate_assay_is_paired_deterministic_and_read_only(tmp_path):
    from simulation.electronic.assay import common_substrate_assay, dominant_from_world
    s = Store(tmp_path)
    try:
        w, _ = s.load_or_create(Config(seed=7, max_population=48, memory_words=1024,
                                       cpu_slots=384, founders=4))
        run(w, 80)
        s.save(w)
        before = w.fingerprint()
        source = dominant_from_world(tmp_path)
        a = common_substrate_assay(source, ticks=60, replicates=2, seed=900,
                                   population=24)
        b = common_substrate_assay(source, ticks=60, replicates=2, seed=900,
                                   population=24)
        assert a == b
        assert a['replicates'] == 2
        assert all(not cfg['mutation_enabled'] and cfg['mutation_rate'] == 0
                   for cfg in a['assay_configs'])
        assert s.load_or_create()[0].fingerprint() == before
    finally:
        s.close()


def test_selection_evidence_page_separates_living_censoring(tmp_path):
    from simulation.electronic.tui import Reader, render
    s = Store(tmp_path)
    try:
        w, _ = s.load_or_create()
        with s.db:
            s.db.executemany('INSERT INTO ancestry VALUES (?,?,?,?,?,?,?,?,?)', [
                (100, 1, 1, 1, 5, 'type-a', '[1,2,5,9]', 1, 3),
                (101, 1, 1, 2, None, 'type-a', '[1,2,5,9]', 1, 0),
                (102, 1, 1, 3, 8, 'type-b', '[1,2,5,10]', 1, 0),
            ])
        reader = Reader(tmp_path)
        try:
            data = reader.read(page=7)
            item = next(x for x in data['selection_evidence'] if x['genotype'] == 'type-a')
            assert (item['completed'], item['alive'], item['mean_offspring']) == (1, 1, 3)
            assert '不会被当作零子代' in render(data, page=7)
        finally:
            reader.close()
    finally:
        s.close()


def test_electronic_morphology_separates_body_plan_from_opcode_identity(tmp_path):
    from simulation.electronic.phenotype import morphology_id, phenotype
    from simulation.electronic.tui import Reader, render
    xor = [int(Op.READ), int(Op.XOR), int(Op.EMIT), int(Op.RESERVE),
           int(Op.COPY), int(Op.DIVIDE)]
    add = [int(Op.READ), int(Op.ADD), int(Op.EMIT), int(Op.RESERVE),
           int(Op.COPY), int(Op.DIVIDE)]
    looped = xor[:-1] + [int(Op.COPY_LOOP), int(Op.DIVIDE), int(Op.RESTART)]
    assert morphology_id(xor) == morphology_id(add)
    assert morphology_id(xor) != morphology_id(looped)
    assert phenotype(xor)['role'] == '定居／异或复制体'
    assert phenotype([int(Op.HOP), *xor])['mobile']
    s = Store(tmp_path)
    try:
        w, _ = s.load_or_create()
        s.save(w)
        reader = Reader(tmp_path)
        try:
            data = reader.read(page=9)
            frame = render(data, width=100, height=30, page=9)
            assert '电子体态' in frame and '感-算-出-预-拷-环-分-控' in frame
        finally:
            reader.close()
    finally:
        s.close()
