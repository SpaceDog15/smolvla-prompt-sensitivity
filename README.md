# SmolVLA Prompt-Sensitivity Benchmark (LIBERO-Object)

Paired evaluation of fine-tuned `SmolVLA` (450M) on `LIBERO-Object` across neutral adverb suffix perturbations ($k \in \{0, 1, 2, 4\}$).

- **Rollouts:** 3,600 paired episodes (9 checkpoints: 3 seeds $\times$ 3 data scales, 10 tasks, 10 initial states)
- - **Dataset:** [Hugging Face Dataset](https://huggingface.co/datasets/antrikshhh/smolvla-libero-object-prompt-sensitivity)

## Main Results (Success Rate %)

| Data Scale | $k=0$ | $k=1$ | $k=2$ | $k=4$ | $\Delta_{0\to4}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `d10` | 82.0 | 70.0 | 57.0 | 36.0 | −46.0 pp |
| `d25` | 90.0 | 79.7 | 63.0 | 40.3 | −49.7 pp |
| `dall` | 93.7 | 84.3 | 75.7 | 55.0 | −38.7 pp |

## Paired Flips vs. $k=0$ (Exact McNemar, two-sided)

- **`dall` ($k=0 \to 4$):** 125 regressions (`1→0`) vs. 9 fixes (`0→1`), $p = 2.88 \times 10^{-27}$
- **`d10` ($k=0 \to 4$):** 153 regressions (`1→0`) vs. 15 fixes (`0→1`), $p = 5.70 \times 10^{-30}$

## Reproducing

Run `scripts/eval_paired.py` inside a LeRobot environment with LIBERO-Object installed. Each `(task_id, init_state_id)` is deterministically reset to the identical MuJoCo state across all $k$ values, with a rotating 20-adverb cycle.
