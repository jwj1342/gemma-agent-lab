"""Verify released evidence and policy-v2 tables without replaying any agent action."""

import argparse
import ast
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row['task_id'], row['run'], str(row['step_id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--historical-audit', type=Path)
    parser.add_argument('--write-verification', action='store_true')
    args = parser.parse_args()
    package = Path(__file__).resolve().parent

    def rows(name):
        with (package / name).open(newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))

    manifest = json.loads((package / 'evidence-manifest.json').read_text())
    calls = rows('call-evidence.csv')
    reads = rows('read-evidence.csv')
    annotations = rows('human-annotations.csv')
    events = rows('compaction-events.csv')
    runs = rows('run-summary.csv')
    bounds = rows('edit-boundaries.csv')
    callmap = {key(r): r for r in calls}
    readmap = {key(r): r for r in reads}
    assert len(calls) == len(callmap) == 270
    assert len(reads) == len(readmap) == 57
    assert len(runs) == len(bounds) == len(manifest['source_files']) == 9
    assert len(events) == 13
    assert sha(package / 'human-annotations.csv') == manifest['policy_revision']['historical_human_annotations_sha256']
    assert sum(bool(a['human_usefulness']) for a in annotations) == 11
    assert sum(bool(a['human_execution']) for a in annotations) == 2
    for a in annotations:
        c = callmap[key(a)]
        assert c['human_usefulness'] == a['human_usefulness']
        assert c['human_execution'] == a['human_execution']
        assert c['human_rationale'] == a['rationale']

    verified_reads = missing_requests = 0
    for src, run, boundary in zip(manifest['source_files'], runs, bounds):
        task, seed = src['task_id'], src['run']
        assert (task, seed) == (run['task_id'], run['run']) == (boundary['task_id'], boundary['run'])
        for name, digest in src['files'].items():
            assert sha(args.source_root / name) == digest
        directory = args.source_root / seed / 'tasks' / task
        trace = json.loads((directory / 'trace.json').read_text())
        outcome = json.loads((directory / 'outcome.json').read_text())
        assert str(outcome['resolved']) == run['resolved'] == boundary['resolved']
        selected_events = [e for e in events if (e['task_id'], e['run']) == (task, seed)]
        drops, previous = [], None
        for step in trace['steps']:
            tokens = (step.get('metrics') or {}).get('prompt_tokens')
            if isinstance(tokens, (int, float)):
                if previous is not None and previous - tokens > 2500:
                    drops.append(step['step_id'])
                previous = tokens
        assert drops == [int(e['step_id']) for e in selected_events]
        assert ','.join(map(str, drops)) == run['drop_steps']
        assert all(int(e['missing_metric_steps_between']) == 0 for e in selected_events)
        seen, writes, missing, count, first_a, first_b = {}, [], [], 0, None, None
        for step in trace['steps']:
            requests = step.get('tool_calls', [])
            if not requests:
                continue
            assert len(requests) == 1
            tc, sid = requests[0], step['step_id']
            count += 1
            c = callmap[task, seed, str(sid)]
            assert c['tool'] == tc['function_name'] and int(c['recorded_call']) == count
            try:
                obs = json.loads(step.get('observation', {}).get('content', ''))
            except (ValueError, TypeError):
                obs = {}
            if tc['function_name'] in ('edit_file', 'write_file'):
                if first_a is None:
                    first_a = sid
                if obs.get('status') == 'ok' and first_b is None:
                    first_b = sid
            if tc['function_name'] == 'edit_file' and 'old_string' not in tc['arguments']:
                assert 'old_string' in step['observation']['content']
                missing.append(sid)
            if tc['function_name'] == 'read_file':
                assert obs['status'] == 'ok'
                r = readmap[task, seed, str(sid)]
                start = obs['start_line']
                end = min(obs['end_line'], start + len(obs['content'].splitlines()) - 1)
                old = seen.setdefault(obs['filepath'], {})
                previous_lines = [n for n in range(start, end + 1) if n in old]
                crossing = [n for n in previous_lines if any(old[n] < d <= sid for d in drops)]
                assert (int(r['actual_start']), int(r['actual_end'])) == (start, end)
                assert int(r['previously_read_lines']) == len(previous_lines)
                assert int(r['new_lines_vs_read_file_only']) == end - start + 1 - len(previous_lines)
                assert int(r['previous_lines_crossing_drop_since_latest_read']) == len(crossing)
                assert int(r['previous_lines_without_drop_since_latest_read']) == len(previous_lines) - len(crossing)
                assert str(not writes) == r['pre_confirmed_source_write']
                for n in range(start, end + 1):
                    old[n] = sid
                verified_reads += 1
            if tc['function_name'] in ('edit_file', 'write_file') and obs.get('status') == 'ok' and not tc['arguments']['filepath'].startswith('/tmp'):
                assert obs.get('diff'), 'An accepted response alone is not mutation evidence'
                seen.pop(tc['arguments']['filepath'], None)
                writes.append(sid)
            if (task, seed, sid) == ('rich_3506', 'run-s1', 23):
                assert tc['function_name'] == 'run_command' and obs['exit_code'] == 0
                assert 'sed -i' in tc['arguments']['command'] and 'pos = 0' in tc['arguments']['command']
                assert 'pos = 0' in (directory / 'prediction.json').read_text()
                seen.pop('rich/segment.py', None)
                writes.append(sid)
        assert writes == src['confirmed_source_write_steps']
        assert str(first_a or '') == boundary['first_any_editor_request_step']
        assert str(first_b or '') == boundary['first_any_accepted_editor_step']
        assert str(writes[0] if writes else '') == boundary['first_confirmed_source_write_step']
        assert count == int(run['recorded_tool_calls'])
        assert missing == src['missing_old_string_steps']
        assert len(missing) == int(run['malformed_edit_requests'])
        missing_requests += len(missing)
    assert verified_reads == 57 and missing_requests == 71
    assert sha(args.source_root / 'compaction-events.csv') == manifest['official_events_sha256']
    with (args.source_root / 'compaction-events.csv').open(newline='') as stream:
        identities = {(r['task_id'], r['run']) for r in runs}
        released = [e for e in csv.DictReader(stream) if (e['task_id'], e['run']) in identities]
    event_key = lambda e: (e['task_id'], e['run'], e['step_id'], e['drop'])
    assert sorted(map(event_key, released)) == sorted(map(event_key, events))

    for row in calls + reads:
        read = readmap.get(key(row))
        cross = bool(read and int(read['previous_lines_crossing_drop_since_latest_read']) > 0)
        utility = row['human_usefulness']
        expected = ('cross_compaction_reread', 'False') if cross else (
            ('reviewed_redundant', 'True') if utility == 'redundant' else
            ('reviewed_nonredundant', 'False') if utility else ('unadjudicated', ''))
        assert (row['redundancy_assessment'], row['redundancy_counted']) == expected
        assert row['context_reacquisition_overhead'] == str(cross)
        assert row['redundancy_policy_version'] == 'v2' and row['human_judgment_policy_version'] == 'v1'
        if read:
            assert row['human_usefulness'] == read['human_usefulness']
    changes = rows('policy-revisions.csv')
    expected_changes = {('fastapi_5624', 'run-s1', '15'), ('fastapi_5624', 'run-s2', '20'), ('fastapi_5624', 'run-s2', '23')}
    assert len(changes) == 3 and {key(r) for r in changes} == expected_changes
    assert {key(r) for r in reads if r['human_usefulness'] == 'redundant' and r['redundancy_counted'] == 'False'} == expected_changes
    for run in runs:
        match = lambda r: (r['task_id'], r['run']) == (run['task_id'], run['run'])
        rr = [r for r in reads if match(r) and r['pre_confirmed_source_write'] == 'True']
        cc = [r for r in calls if match(r) and r['phase'] == 'pre_edit']
        calculated = dict(pre_source_write_calls=len(cc), pre_source_write_reads=len(rr),
            wholly_previous_reads=sum(r['novelty'] == 'wholly_previous_range' for r in rr),
            mixed_reads=sum(r['novelty'] == 'mixed_previous_and_new' for r in rr),
            new_range_reads=sum(r['novelty'] == 'new_range' for r in rr),
            reads_crossing_token_drop=sum(int(r['previous_lines_crossing_drop_since_latest_read']) > 0 for r in rr),
            human_confirmation_reads=sum(r['human_usefulness'] == 'confirmation' for r in rr),
            historical_human_redundant_reads_v1=sum(r['human_usefulness'] == 'redundant' for r in rr),
            counted_redundant_reads_v2=sum(r['redundancy_counted'] == 'True' for r in rr),
            context_reacquisition_reads_v2=sum(r['context_reacquisition_overhead'] == 'True' for r in rr),
            utility_unadjudicated_reads=sum(not r['human_usefulness'] for r in rr),
            human_redundant_other_calls=sum(r['tool'] != 'read_file' and r['human_usefulness'] == 'redundant' for r in cc))
        for field, value in calculated.items():
            assert int(run[field]) == value, (run['task_id'], run['run'], field)
    for group in rows('group-summary.csv'):
        selected = [r for r in runs if (r['resolved'] == 'True') == (group['outcome'] == 'success')]
        assert len(selected) == int(group['attempts'])
        for field, value in group.items():
            if field in selected[0] and value.isdigit():
                assert sum(int(r[field]) for r in selected) == int(value)
        assert group['counted_redundant_reads_v2'] == '0'
    assert sum(int(r['utility_unadjudicated_reads']) for r in runs) == 36

    checks = ['36 released source hashes and 9 independent outcomes verified',
              '270 requests, 71 missing-old_string requests and 13 released token-drop events verified',
              '57 read ranges and latest-exposure links recomputed; A/B/C boundaries checked',
              'Original human annotations unchanged; v2 policy fields and exactly three changed redundancy decisions verified',
              'Run and group summaries recomputed; unadjudicated utility remains explicit']
    historical = None
    if args.historical_audit:
        old_calls = [json.loads(line) for line in (args.historical_audit / 'calls.jsonl').read_text().splitlines() if line.strip()]
        assert len(old_calls) == 3012 and len({r['id'] for r in old_calls}) == 108
        assert Counter(r['category'] for r in old_calls) == dict(locate=1931, edit=97, verify=475, **{'error/retry': 275, 'other': 234})
        historical = {name: sha(args.historical_audit / name) for name in ['calls.jsonl', 'summary.json', 'per-attempt.csv']}
        checks.append('Historical 3,012 recorded requests across 108 attempts and category totals reconciled')
    artifacts = {}
    for path in sorted(package.iterdir()):
        if not path.is_file() or path.name == 'verification.json':
            continue
        text = path.read_text()
        assert not re.search('[\u4e00-\u9fff]', text), path.name
        assert all(line == line.rstrip() for line in text.splitlines()), path.name
        if path.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', text):
                if not link.startswith('https://'):
                    assert (path.parent / link).exists(), (path.name, link)
        if path.suffix == '.py':
            ast.parse(text)
        artifacts[path.name] = sha(path)
    checks.append('English content, local Markdown links, Python syntax and whitespace checked')
    result = dict(status='pass', date='2026-11-25', policy_version='v2', checks=checks,
        limitations=['No inference, trace command or verifier replay',
                     'Policy exemption does not establish usefulness, forgetting or avoidable cost',
                     '36 pre-source-write reads remain individually unadjudicated for usefulness'],
        historical_audit_sha256=historical, artifact_sha256=artifacts)
    if args.write_verification:
        (package / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    else:
        recorded = json.loads((package / 'verification.json').read_text())
        assert recorded['artifact_sha256'] == artifacts, 'Artifact changed since verification was recorded'
        assert recorded['policy_version'] == 'v2' and recorded['status'] == 'pass'
    print(json.dumps(dict(status='pass', source_files=36, requests=270, reads=57,
                         revised_labels=len(changes), artifacts=len(artifacts),
                         historical_audit_checked=historical is not None), indent=2))


if __name__ == '__main__':
    main()
