# Autonomous repair v2 experiments

[Design decision](AUTONOMY_V2.md) · [Baseline 0ab70d8](https://github.com/drtikov/microbrainsforagents/commit/0ab70d89c374c7f7411ae5e49734749737c10a82)

Four local experiments on Windows with Python 3.10.6. Run the Python blocks independently from a clean baseline checkout. The first uses Git to enumerate tracked paths and reads the working tree. The second uses disposable SQLite registries. The fourth needs the Blackbox extra. No worker was started against a persistent installation.

## 1. Which existing Python functions fit the current worker?

The scan counted tracked Python files in the package, excluding paths with a `tests` or `autonomy` component. It tried [the actual parser](../aetheris_microbrains/autonomy/machine.py) on each module and on the source regenerated from each top-level synchronous function. The final pass removed function docstrings, return annotations and ordinary positional parameter annotations only.

| Measurement | Count |
|---|---:|
| Python modules considered | 486 |
| Whole modules accepted | 0 |
| Top-level synchronous functions | 2,427 |
| Individual functions accepted after regeneration | 0 |
| Functions with just a return statement after docstring removal | 260 |
| Functions accepted after the limited normalization | 0 |

An extracted function is a probe of syntax eligibility. Its imports, calling conventions and permissions would still require checks. The scan omits methods, nested functions and external projects. The result supports investment in new execution profiles and programmatic enrollment. It cannot estimate industry-wide coverage.

```python
import ast, subprocess
from pathlib import Path
from aetheris_microbrains.autonomy.machine import parse

paths = subprocess.check_output(['git', 'ls-files', '-z', '--', 'aetheris_microbrains'], text=True).split(chr(0))
files = [Path(p) for p in paths if p.endswith('.py')
         and not set(Path(p).parts) & {'tests', 'autonomy'}]
modules, functions, fits, simple, stripped = [], [], [], [], []
for path in files:
    source = path.read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    try:
        parse(source)
        modules.append(path)
    except ValueError:
        pass
    for func in tree.body:
        if not isinstance(func, ast.FunctionDef):
            continue
        functions.append(func)
        try:
            parse(ast.unparse(func))
            fits.append(func)
        except ValueError:
            pass
        if ast.get_docstring(func) is not None:
            func.body = func.body[1:]
        if len(func.body) == 1 and isinstance(func.body[0], ast.Return):
            simple.append((str(path), func))
        func.returns = None
        for arg in func.args.args:
            arg.annotation = None
        try:
            parse(ast.unparse(func))
            stripped.append((str(path), func))
        except ValueError:
            pass
print(len(files), len(modules), len(functions), len(fits), len(simple), len(stripped))
```

## 2. What escapes the current checks?

Start with the [existing demo contract](../aetheris_microbrains/autonomy/cli.py). Vary the threshold in the initial function from zero to four. Run the built-in generator with its normal defaults. Independently score the active snapshot on 48 inputs. The test-specific intended behavior is to return a strictly positive input unchanged and return null otherwise, regardless of the previous value. This stronger requirement was supplied for the experiment. The seven registered cases alone cannot uniquely determine it.

| Initial threshold | Job result | Wrong before | Wrong in active snapshot after | Return for (4, 1) | Next detection |
|---:|---|---:|---:|---|---|
| 0 | finalized | 9 | 0 | 1 | healthy |
| 1 | finalized | 13 | 4 | null | healthy |
| 2 | rolled_back | 17 | 17 | 4 | same job |
| 3 | rolled_back | 21 | 21 | 4 | same job |
| 4 | rolled_back | 24 | 24 | 4 | same job |

Each job recorded one candidate attempt and eight probe slots. For threshold one, the patch correctly clears stale data at zero but rejects a valid one. Every registered check still passes. The four disagreements are the four choices of prior state at input one. For thresholds two through four, the canary detects the startup regression. Restoring the previous snapshot leaves its original defect intact. The repeated event identifies the existing job as designed.

```python
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from aetheris_microbrains.autonomy import machine
from aetheris_microbrains.autonomy.cli import example
from aetheris_microbrains.autonomy.controller import Controller
from aetheris_microbrains.autonomy.store import Registry

grid = list(product([None, 0, 4, 9], range(-2, 10)))
wanted = [x if x > 0 else None for old, x in grid]

def errors(src):
    return sum(a != b for a, b in zip(machine.compute(src, grid), wanted))

for k in range(5):
    with TemporaryDirectory() as d:
        c = Controller(Registry(Path(d) / 'probe.sqlite'))
        source, plan = example()
        source = source.replace('value > 0', f'value > {k}')
        c.registry.enroll('probe', source, plan)
        key = c.detect('probe', 'first')
        result = c.consume(key)
        current, active = c.registry.current('probe')
        next_key = c.detect('probe', 'next')
        print(k, result['state'], errors(source), errors(active),
              c.invoke('probe', [4, 1])['result'],
              'healthy' if next_key is None else 'same' if next_key == key else 'new',
              len(result['attempts']), result['probes'])
```

## 3. Does a counterexample guide a second candidate?

Use the same 48 cases, the existing bounded evaluator and a deliberately narrow family of possible repairs. Each candidate has already replaced the stale fallback with null. Its only remaining free parameter is a threshold in 0 through 4. Search starts at the input variant's threshold. When a positive value was suppressed, the threshold must be smaller than that value within this grammar.

| Starting threshold | Thresholds evaluated | Disagreements in final candidate |
|---:|---|---:|
| 0 | 0 | 0 |
| 1 | 1, 0 | 0 |
| 2 | 2, 0 | 0 |
| 3 | 3, 0 | 0 |
| 4 | 4, 0 | 0 |

This tests a search rule. It uses the full grid during synthesis, so these results measure fit to a finite contract. There is no independent generalization result. The script does not invoke admission, simulate a canary, execute a rollback or measure unattended production recovery. The threshold update is valid only for this candidate family.

```python
from itertools import product
from aetheris_microbrains.autonomy import machine

grid = list(product([None, 0, 4, 9], range(-2, 10)))
# External contract for this experiment, fixed before synthesis.
want = [x if x > 0 else None for old, x in grid]
for k in range(5):
    lo, hi = 0, 4
    guess = k
    tried = []
    while lo <= hi and len(tried) < 3:
        tried.append(guess)
        src = f'def refresh(old, value): return value if value > {guess} else None'
        got = machine.compute(src, grid)
        bad = [i for i in range(len(grid)) if got[i] != want[i]]
        if not bad:
            break
        # The threshold must be strictly below every wrongly suppressed positive.
        hi = min(grid[i][1] for i in bad if want[i] is not None) - 1
        guess = (lo + hi) // 2
    assert not bad
    print(k, tried, len(bad))
```

## 4. Can two real adapters share one projection rule?

Compare [Ouroboros](../aetheris_microbrains/blackbox/adapters/ouroboros.py) and [RSI](../aetheris_microbrains/blackbox/adapters/rsi.py) on two synthetic keys. Each key is absent, null, zero, false, empty text, a positive integer or nonempty text. An unrelated key is present in every case. The tests call the existing helpers directly.

**Observed results** include 49 input combinations, 13 different projections. The differences occur exactly when at least one selected key has a null value. Ouroboros omits explicit nulls. RSI keeps them. Both omit the unrelated key. This establishes distinct current semantics, without deciding that either is defective. Full event import, redaction and storage require further checks.

```python
from itertools import product
from aetheris_microbrains.blackbox.adapters import ouroboros, rsi

keys = ('a', 'b')
values = [None, 0, False, '', 3, 'ok']
missing = object()
diff = 0
for pair in product([missing, *values], repeat=2):
    row = {k: v for k, v in zip(keys, pair) if v is not missing}
    row['extra'] = 'omitted'
    left = ouroboros._pick(row, keys)
    right = rsi._pick(row, keys)
    assert 'extra' not in left and 'extra' not in right
    assert (left != right) == any(v is None for v in pair)
    diff += left != right
print(49, diff)
```

A repair system that merges these two contracts because the helpers have the same name would erase a real distinction. An autonomous compiler should select the adapter-specific rule using a versioned identity and automatically reject an ambiguous match.
