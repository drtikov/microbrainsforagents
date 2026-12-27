# Two local checks behind autonomous repair

[Architecture and decision rules](AUTONOMOUS_REPAIR.md) · [Repository snapshot](https://github.com/drtikov/microbrainsforagents/commit/6fbc8dfcb6b29431a96bb5ba12c596469b3ddb7c)

These are retrospective design inputs. Neither check measures deployment performance. Both ran on Windows x86-64 with CPython 3.10.6. Run from a clone containing the referenced history. Neither script checks out another revision or changes tracked files.

## 1. How often do tests and implementation change together?

I counted the last 100 non-merge commits on the first-parent history ending at `6fbc8df`. A path counts once per commit, including additions and deletions. The first and last selected commits were `6fbc8df` and `d7a4552`.

| Question | Count |
|---|---:|
| Commits sampled | 100 |
| Touched a Python file under `aetheris_microbrains/core/` | 56 |
| Of those 56, also touched Python under `aetheris_microbrains/tests/` | 55 |
| Of those 56, also touched `pyproject.toml` or a workflow | 26 |

The last two rows overlap. These are commits in one repository. They say nothing about who wrote the changes, whether tests were weakened or how many fixes would qualify for a controlled comparison. They show why rejecting every change containing test edits would exclude nearly the entire local core sample. Accept the submitted tests as a separate source of information and independently pin the checks that determine the comparison.

```python
import subprocess

log = subprocess.check_output([
    'git', 'log', '--no-renames', '--first-parent', '--no-merges', '-100',
    '--format=@@%H', '--name-only', '6fbc8dfcb6b29431a96bb5ba12c596469b3ddb7c'
], text=True, encoding='utf-8')
sets = [set(c.strip().splitlines()[1:]) - {''} for c in log.split('@@')[1:]]
def touches(paths, name):
    return any(p.startswith('aetheris_microbrains/' + name + '/')
               and p.endswith('.py') for p in paths)
core = [ps for ps in sets if touches(ps, 'core')]
print(len(sets), len(core), sum(touches(ps, 'tests') for ps in core),
      sum(any(p == 'pyproject.toml' or p.startswith('.github/workflows/')
              for p in ps) for ps in core))
```

## 2. Can a narrow comparison reveal something a coarse check misses?

I selected the [parent implementation](https://github.com/drtikov/microbrainsforagents/blob/3af995f13ec1cc5452e86d815e05dd17e04a96a9/aetheris_microbrains/core/conformal_safety.py) and the [updated implementation](https://github.com/drtikov/microbrainsforagents/blob/50c3ae97fe4133c35f8b248fe1890be3e2f62c85/aetheris_microbrains/core/conformal_safety.py) of `ConformalPerceptionCalibrator`. The question is whether a failed attempt to recalibrate leaves the old bound usable. The intended behavior here follows the changed implementation. In autonomous operation a host-pinned contract must supply this expectation independently of generated fixes.

Each run used a fresh temporary directory and interpreter. Order was parent, update, update, parent. Both repetitions on each side agreed.

| Observation in order | Parent | Update | Role in a future plan |
|---|---|---|---|
| Request a bound on a new instance | Unavailable | Unavailable | Guard |
| Calibrate four scores with alpha 0.4 and request the bound | 0.4 | 0.4 | Guard |
| Recalibrate with an empty list | ValueError | ValueError | Guard |
| Request the bound again on the same instance | **0.4** | **Unavailable** | Target |

The first three checks alone cannot distinguish the two implementations. The last observation captures a state transition. A test that constructs a new calibrator before the last read would miss it. The comparison says nothing about statistical coverage, the other files in the commit or physical operation.

| Git revision | SHA-256 of the extracted module bytes |
|---|---|
| `3af995f` | `87a1d9ad710de04681bb7d837f91c1795e023f6ecc270af06b8bdd1c86eab96b` |
| `50c3ae9` | `d155dee7fda2bd180263f5f7f2ea9d066cc6aedcb0e824c3f9b02c75b189577e` |

### Reproduction

The following script runs the two known repository modules locally. Use only in a trusted clone with these pinned revisions. The interpreter flags reduce environment dependencies. They provide no OS containment. This experiment used trusted historical code, inspected output and a single file. It did not issue authenticated receipts or execute the proposed repair controller.

```python
from pathlib import Path
import hashlib, subprocess, sys, tempfile

path = 'aetheris_microbrains/core/conformal_safety.py'
refs = ('3af995f13ec1cc5452e86d815e05dd17e04a96a9',
        '50c3ae97fe4133c35f8b248fe1890be3e2f62c85')
probe = '''
import runpy
C = runpy.run_path('subject.py')['ConformalPerceptionCalibrator']
c = C(alpha=0.4)
def bound():
    try:
        return c.error_bound()
    except RuntimeError:
        return 'unavailable'
print('fresh', bound())
c.calibrate([0.6, 0.1, 0.22, 0.4])
print('valid', bound())
try:
    c.calibrate([])
except ValueError:
    print('empty', 'rejected')
else:
    raise RuntimeError('empty input accepted')
print('after', bound())
'''
print(sys.version)
for i in (0, 1, 1, 0):
    raw = subprocess.check_output(['git', 'show', refs[i] + ':' + path])
    with tempfile.TemporaryDirectory() as d:
        Path(d, 'subject.py').write_bytes(raw)
        out = subprocess.check_output(
            [sys.executable, '-I', '-B', '-S', '-c', probe], cwd=d, text=True, timeout=10)
        print(refs[i][:7], hashlib.sha256(raw).hexdigest(), out.splitlines())
```

The example demonstrates a useful discrimination between two implementations. The next experiment must measure how often a machine can select the right check, generate an effective patch, reject ineffective variants and restore a previous revision on failure.
