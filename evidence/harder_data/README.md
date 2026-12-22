# The harder-data run (seeds 9101 to 9140, s = 0.5)

These two files hold the saved numbers of the test declared in the last entry of
[PREREGISTRATION.md](../../PREREGISTRATION.md). No language model was called. The results are
written up in [docs/FINDINGS.md](../../docs/FINDINGS.md#harder-data).

| file | what it holds | code commit | command |
|---|---|---|---|
| `check_b.json` | the check of the harder data before any detector ran, on development seeds 101 to 103: its four checks, the values behind them and the best single measure per type | `29e1453` | `python -m triage_kit.eval.check_b` |
| `results.json` | the one evaluation run: the numbers for each data set, the answers, the README text and the package versions | `5789010` | `python -m triage_kit.eval.harder_data` |

SHA-256 of `results.json`:

```
6416f344c376b5e675148f0786829219e6572b4b955d8621ef9e410aaf4bb12c
```

**Do not run the evaluation again.** It was approved to run once. Any other rerun needs a new
amendment and new seeds. The command also refuses to write over `results.json`.
