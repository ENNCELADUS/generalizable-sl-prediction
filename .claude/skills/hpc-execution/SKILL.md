---
name: hpc-execution
description: Use for H20 setup, data preparation, training or evaluation.
---

# H20 operations

Use `ssh -p 30838 root@10.15.171.204` or port 30757. Confirm changed ports with
the user. Both containers share `/2023533015/VCC_Project`, caches and outputs.
They have separate GPUs. Protect uncommitted work and the host's only copies.

1. Check hostname, checkout, branch, HEAD, working tree, `nvidia-smi` and running jobs.
   Check torch, accelerate and state in the interpreter for the command. See
   `hpc/run.sh --help` and the relevant section of `hpc/README.md`.
2. Test locally. Sync code only through Git. Commit and push, run `hpc/pull.sh [BRANCH]`
   on the host and confirm the SHA before launch. No agent forwarding. On a rebuilt
   container check the shared Git binary in `hpc/pull.sh` and `libcurl3-gnutls`.
3. Set CUDA_VISIBLE_DEVICES, OMP_NUM_THREADS and MKL_NUM_THREADS. Check
   `/sys/fs/cgroup/cpu.max` for the container limit. Budget CPU across jobs.
   Report an OOM before changing batch size.
4. Use a persistent session or nohup with a unique log under `outputs/launches/`.
   Reconnect to verify startup. Give the exact launch command. Verify completion
   from the log and expected run artifacts. A PID proves startup only.
