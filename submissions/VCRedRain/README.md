# VCRedRain — LegacyFlow

- **Environment:** `pytorch/2.6-cu124`
- **Optimization approach:**
  1. **Algorithm:** The baseline computes every pairwise score with four nested loops, which costs O(N²D²). I compute `P @ M` once and then multiply by `P.T`, turning the score computation into two matrix multiplications. The softmax subtracts each row's maximum before `exp` to avoid overflow.
  2. **Vectorization (NumPy):** `np.add.at` performs the scatter-add, so every particle on a duplicate coordinate is accumulated. The diffusion step uses `np.roll` for the periodic boundary and updates the whole grid at once instead of looping over cells in Python.
  3. **Multi-core (Numba):** Profiling showed that diffusion took about 80% of the runtime, so I parallelized it across 4 cores with Numba `prange`, splitting the grid by rows. Time steps depend on each other, so only the work within a single step runs in parallel.
  4. **GPU (PyTorch, the submitted version):** All three phases run on the V100 in float64. The scatter-add uses `index_add_` and the diffusion uses `torch.roll`. CUDA is initialized at import time so that start-up cost is not counted in `solve()`.
- **Median `public_bench` time for each version (cluster compute node):**

  | Version | Time |
  | --- | --- |
  | NumPy | 240.50 ms |
  | Numba (4 cores) | 131.70 ms |
  | PyTorch (V100, float64) | 5.83 ms |

- **Public test results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs error: 14e-13, max rel error: 24e-12)
  - `public_bench` median time: 5.83 ms
- **Notes / AI tools:** I developed the optimization steps and write code with the assistance from Claude. I tested and compared every version on the cluster myself. Edge cases checked: duplicate coordinates (the hotspot mode in `smoke` and `public_medium`, plus the `make_hack_example.py` case where every particle lands on the same cell) and `steps=0`.
