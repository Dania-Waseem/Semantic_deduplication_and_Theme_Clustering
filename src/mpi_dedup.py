
import time
import os
import numpy as np
import pickle
from mpi4py import MPI
from sklearn.metrics.pairwise import cosine_similarity

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Master loads and splits data
if rank == 0:
    q1       = np.load("/content/qqp_emb_q1.npy")
    q2       = np.load("/content/qqp_emb_q2.npy")
    test_idx = np.load("/content/test_idx.npy")

    N        = len(test_idx)
    q1_sub   = q1[test_idx].astype(np.float32)
    q2_sub   = q2[test_idx].astype(np.float32)

    q1_chunks = np.array_split(q1_sub, size)
    q2_chunks = np.array_split(q2_sub, size)

    print(f"[Rank 0] Data loaded. N={N}, processes={size}", flush=True)
else:
    q1_chunks = None
    q2_chunks = None

# Scatter chunks to all workers
q1_local = comm.scatter(q1_chunks, root=0)
q2_local = comm.scatter(q2_chunks, root=0)

# All workers wait here before timing starts
comm.Barrier()
t_start = time.perf_counter()

# Each worker computes similarity on its chunk
local_sims = np.array([
    cosine_similarity(q1_local[i:i+1], q2_local[i:i+1])[0][0]
    for i in range(len(q1_local))
], dtype=np.float32)

print(f"[Rank {rank}] chunk={len(q1_local)} pairs, done in {time.perf_counter()-t_start:.3f}s", flush=True)

# Gather all results back to master
all_sims = comm.gather(local_sims, root=0)
comm.Barrier()
t_end = time.perf_counter()

# Master prints and saves timing
if rank == 0:
    elapsed    = t_end - t_start
    final_sims = np.concatenate(all_sims)

    print(f"[Rank 0] MPI Processes : {size}",            flush=True)
    print(f"[Rank 0] N pairs       : {len(final_sims)}", flush=True)
    print(f"[Rank 0] Time          : {elapsed:.4f}s",    flush=True)

    os.makedirs("results/metrics", exist_ok=True)

    import pandas as pd
    pd.DataFrame([{
        "n_processes": size,
        "N"          : len(final_sims),
        "time_sec"   : round(elapsed, 4),
    }]).to_csv(f"results/metrics/mpi_result_{size}proc.csv", index=False)

    np.save("results/metrics/mpi_sims.npy", final_sims)
    print(f"[Rank 0] Saved: mpi_result_{size}proc.csv", flush=True)

MPI.Finalize()
