"""Verify the redacted evidence archive locally with Python 3.9 or later."""
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ARMS = ('A1', 'B1', 'B2', 'A2')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def main():
    for line in (BASE / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        check(Path(name).name == name, 'invalid filename')
        check(hashlib.sha256((BASE/name).read_bytes()).hexdigest() == digest, 'digest mismatch for '+name)
    with (BASE / 'observations.csv').open(newline='') as f:
        data = list(csv.DictReader(f))
    summary = json.loads((BASE / 'aggregate.json').read_text())
    check([int(r['position']) for r in data] == list(range(1,101)), 'ordered positions')
    for r in data:
        n = int(r['position'])
        for a in ARMS:
            check(int(r[a+'_reused_tokens']) == (2096 if a[0]=='A' and n>1 else 0), 'cache counter')
            check(r[a+'_correct'] in ('0','1') and r[a+'_length_stop'] in ('0','1'), 'bad grade or stop')
        check(r['same_prompt_and_length']=='1', 'prompt mismatch')
        check(r['A_text_repeats']==r['B_text_repeats']=='1', 'unstable text')
        check(r['A1_B1_different_text']==r['A2_B2_different_text'] and r['A1_B1_different_text'] in ('0','1'), 'different text comparison')
        for key in ('_correct', '_length_stop'):
            for letter in 'AB':
                check(r[letter+'1'+key] == r[letter+'2'+key], 'unstable grade or stop')
    for a in ARMS:
        correct = sum(int(r[a+'_correct']) for r in data)
        hits = sum(int(r[a+'_reused_tokens'])>0 for r in data)
        caps = sum(int(r[a+'_length_stop']) for r in data)
        run = summary['per_run'][a]
        check((correct,hits,caps)==(run['correct'],run['hits'],run['truncated']), 'arm totals')
        print(a, 'correct', correct, 'hits', hits, 'length stops', caps)
    changes = [r for r in data if r['A1_correct'] != r['B1_correct']]
    clean = [r for r in data if all(r[a+'_length_stop']=='0' for a in ARMS)]
    text = sum(int(r['A1_B1_different_text']) for r in data)
    c = summary['counts']
    check(len(changes)==c['score_changed_A1_B1']==c['score_changed_A2_B2']==3, 'grade changes')
    check(text==c['text_changed_A1_B1']==c['text_changed_A2_B2']==49, 'text changes')
    check(all(int(r['A1_reused_tokens'])>0 for r in changes), 'unexposed difference')
    check(sum(int(r['A1_correct']) for r in changes)==c['replicated_A_only_correct']==1, 'A direction')
    check(sum(int(r['B1_correct']) for r in changes)==c['replicated_B_only_correct']==2, 'B direction')
    check(len(clean)==98 and all(sum(int(r[a+'_correct']) for r in clean)==78 for a in ARMS), 'length sensitivity')
    print('Changed grades at 1-based positions', [int(r['position']) for r in changes])
    print('Text changes', text, 'of 100. Both paths scored 78 of 98 after excluding length stops.')
    print('Checksums and arithmetic agree. This checks the supplied table only.')


if __name__ == '__main__':
    main()
