# Running Menura on Auburn's Easley Cluster

**Comet Group — Cometary Plasma Modeling project**
**Last updated:** December 2026 (build fixes and GPU-driver workaround from first build attempts)
**Source:** Auburn HPC documentation (https://hpc.auburn.edu/hpc/docs/hpcdocs/build/html/easley/intro.html) plus the Menura v1 source from Zenodo (https://zenodo.org/records/6517018)

This guide has two halves. **Part 1** covers Easley in general: getting an account, logging in, storage, modules, and Slurm. **Part 2** covers what is specific to building and running Menura there.

Throughout, items marked **⚠ Verify** are things the Easley documentation does not state explicitly, or that depend on what is actually installed. Check them the first time you log in and update this file with what you find. That is part of the "lessons learned" deliverable.

---

## Contents

- Part 1 — Using Easley
  - 1.1 What Easley is
  - 1.2 Getting an account
  - 1.3 Logging in
  - 1.4 Login node vs. compute nodes
  - 1.5 Storage: home, scratch, tools
  - 1.6 Moving files
  - 1.7 Software and modules
  - 1.8 Slurm basics
  - 1.9 Interactive jobs
  - 1.10 GPU jobs
- Part 2 — Menura on Easley
  - 2.1 The key mismatch: Menura's defaults vs. Easley's hardware
  - 2.2 One-time setup
  - 2.3 Building Menura for the T4 GPUs
  - 2.4 Choosing the MPI decomposition
  - 2.5 Interactive smoke test
    - 2.5.1 Batch smoke test (when no GPU is free)
    - 2.5.2 Smoke test on the Nova K80 nodes (`nova_gpu`)
    - 2.5.3 Stress test: longer 1 × 1 runs on `nova_gpu`
  - 2.6 The production Slurm script
  - 2.7 Monitoring, outputs, and restarts
  - 2.8 Analyzing results (Python on Easley)
  - 2.9 Troubleshooting
  - 2.10 Known node issue: NVIDIA driver/library mismatch
- Appendix — Command cheat sheet
- Acknowledging Easley in publications

---

# Part 1 — Using Easley

## 1.1 What Easley is

Easley is Auburn's campus HPC cluster, launched in 2020. It is a Dell PowerEdge system with roughly 9,400 cores, 46 TB of RAM, and 3 PB of disk. It uses the **Slurm** scheduler.

Node types that matter for us:

| Partition | Nodes | CPU cores/node | RAM/node | GPUs/node | GPU model |
|---|---|---|---|---|---|
| `general` | 126 | 48 | 192 GB | — | — |
| `bigmem2` | 21 | 48 | 384 GB | — | — |
| `bigmem4` | 9 | 48 | 768 GB | — | — |
| `amd` | 11 | 128 | 256 GB | — | — |
| **`gpu2`** | **9** | 48 | 384 GB | **2** | **Tesla T4** |
| **`gpu4`** | **2** | 48 | 768 GB | **4** | **Tesla T4** |
| `nova_gpu` | 2 | 28 | 128 GB | (K80) | Tesla K80 |

Menura is a GPU code, so **`gpu2` and `gpu4` are our partitions.** That gives at most 18 T4s on `gpu2` and 8 on `gpu4`, shared with every other user on campus.

## 1.2 Getting an account

1. Go to the account request form: https://aub.ie/hpcacct
2. Log in with Auburn credentials.
3. Choose **"Easley"** from the *Machine* drop-down.
4. Select your **sponsor** (John or Steve). Picking the wrong sponsor delays approval.
5. Complete the form, accept the Terms of Use, and submit.

The sponsor gets an email to approve the request. Once approved you receive a welcome email with the Quick Start Guide.

## 1.3 Logging in

**Before you connect you need:**
- **Duo** two-factor authentication set up (manage it at https://duo.auburn.edu/)
- **GlobalProtect VPN** connected. This is required **even on campus and even on AU_WIFI.**

**From a terminal (Mac, Linux, or Windows PowerShell):**

```bash
ssh <auburn-userid>@easley.auburn.edu
```

After your password you will get a Duo prompt. You land in your home directory.

**Windows GUI clients** (PuTTY, MobaXterm, etc.): Host name `easley.auburn.edu`; at "login as" type **only** your username (not `user@easley...`).

**Common problems:**

| Error | Usual cause |
|---|---|
| Connection timed out | VPN not connected |
| Connection failed (GUI client) | `@easley.auburn.edu` typed into the username field |
| No Duo prompt | Duo account needs fixing at duo.auburn.edu |

**Tip — save typing.** On your laptop, add this to `~/.ssh/config`:

```
Host easley
    HostName easley.auburn.edu
    User <auburn-userid>
```

Then `ssh easley` and `scp file easley:~/` both work.

## 1.4 Login node vs. compute nodes

When you SSH in, you are on the **login node**. It is shared by everyone and is for:
- editing files, compiling, submitting jobs, light file management, quick tests

It is **not** for running simulations. Intensive processes on the login node are killed automatically. Real work goes to **compute nodes**, which you reach only through Slurm (Sections 1.8–1.10).

> **For Menura specifically:** compiling with `make` on the login node is fine. Running `./menura` on the login node is not, and won't work anyway since the login node has no GPU.

## 1.5 Storage: home, scratch, tools

All three live on a fast GPFS file system.

| Name | Path | Use it for | Quota | Purged? | Backed up? |
|---|---|---|---|---|---|
| Home | `/home/<userid>` | Source code, builds, scripts, results you keep | 2 TB | No | Yes (daily snapshots, kept 90 days) |
| Scratch | `/scratch` | **Running jobs**, large temporary outputs | 20 TB | **Yes — after 30 days without access** | **No** |
| Tools | `/tools` | System-installed software (read-only for you) | — | No | Yes |

**The recommended scratch workflow:**
1. Make a new scratch directory for each run.
2. Copy inputs (for us: the compiled executable and its `parameters.h`) into it.
3. Run the job there.
4. Within a week, copy the results you need back to home.
5. Delete the scratch directory.

Home backups are not a substitute for your own archive. Copy important results to your own machine or the project drive.

**Useful commands:**

```bash
checkquota      # your disk usage
expiredfiles    # files in scratch about to be purged
```

⚠ **Verify:** whether you should use `/scratch/$USER` or another layout. The docs only say `/scratch`. Run `ls -ld /scratch/$USER` after your first login.

## 1.6 Moving files

VPN and Duo are required for transfers too.

**Small transfers — `scp` (from your laptop):**

```bash
# upload
scp -r /path/to/local_dir <userid>@easley.auburn.edu:/home/<userid>/target/

# download
scp -r <userid>@easley.auburn.edu:/home/<userid>/results/ /path/to/local/
```

`rsync -avP` works the same way and is better for re-syncing a folder, since it only sends what changed.

**Large transfers — Globus** (recommended for big output sets):
1. Go to globus.org, log in with "Auburn University", then open **File Manager**.
2. Collection for Easley: **`auburn#easley`**.
3. For your laptop, install Globus Connect Personal.
4. Type a path such as `/scratch/...` in the Path box, select files, and click Start.

Globus resumes automatically if the connection drops, which makes it the right tool for multi-GB Menura output sets.

**Windows:** WinSCP gives drag-and-drop for small transfers.

## 1.7 Software and modules

Easley uses **Lmod environment modules**. Software is not on your `PATH` until you load its module.

| Command | What it does |
|---|---|
| `module avail [name]` | List available modules (optionally filter by name) |
| `module show <module>` | Show what a module changes in your environment |
| `module whatis <module>` | Short description |
| `module load <module>` | Load a module |
| `module unload <module>` | Unload a module |
| `module list` | Show loaded modules |
| `module purge` | Unload everything (good start for a job script) |

Modules the docs mention by name: `cuda11.0/toolkit` (in the GPU example) and `openmpi/...` (in a compile example, version 1.8.3, which is very old). There are certainly newer versions.

⚠ **Verify on first login:**

```bash
module avail cuda
module avail openmpi
module avail gcc
module avail python     # or: module avail anaconda
```

Record the exact module names you end up using in Section 2.2.

Custom software, such as Menura, should be built **in your home directory.** Missing open-source software can be requested at https://aub.ie/hpcsw, or email hpcadmin@auburn.edu.

## 1.8 Slurm basics

You request resources (nodes, cores, GPUs, memory, time) by writing a **job script** with `#SBATCH` lines and submitting it with `sbatch`. Slurm queues it and runs it when resources free up.

**Minimal example:**

```bash
#!/bin/bash
#SBATCH --job-name=myJob
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=general
#SBATCH --time=01:00:00            # D-HH:MM:SS
#SBATCH --output=job-%j.out        # %j = job ID
#SBATCH --error=job-%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=<you>@auburn.edu

echo "Hello from $(hostname)"
```

**Defaults if you don't specify** (always specify them anyway):

| Option | Default |
|---|---|
| `--time` | 2 days (`2-00:00:00`) |
| `--nodes` | 1 |
| `--ntasks` | 1 |
| `--partition` | `general` |
| `--mem` on `gpu2` | 7 GB (total node: 384 GB) |
| `--mem` on `gpu4` | 15 GB (total node: 768 GB) |

**Job commands:**

| Task | Command |
|---|---|
| Submit | `sbatch job.sh` |
| My jobs | `squeue -u $USER` |
| One job | `squeue -j <jobid>` |
| Estimated start time | `squeue --start -j <jobid>` |
| Full job details | `scontrol show job <jobid>` |
| Cancel | `scancel <jobid>` |
| Hold / release | `scontrol hold <jobid>` / `scontrol release <jobid>` |
| Partition info | `sinfo`, `sinfo -p gpu2`, `sinfo -t idle` |
| Pending jobs on a partition | `squeue -t PD -p gpu2` |
| Lab capacity (if any) | `my_capacity` |

**Job states:** `PD` pending, `R` running, `CG` completing, `CA` cancelled, `F` failed.

**Partitions and preemption.** The community partitions (`general`, `gpu2`, `gpu4`, …) are open to all users, first-come, first-served, and **jobs there can be preempted** (stopped and requeued) by a PI who owns those nodes. If a lab or department partition exists for our group (run `my_capacity` or `sinfo`), it would get priority. ⚠ **Verify** whether the Comet Group has any purchased capacity.

> **Why preemption matters for Menura:** a preempted job restarts from scratch unless the code writes restart files. Keep production runs short enough to finish, or use Menura's restart procedure (Section 2.7).

**Job arrays** run many similar jobs (e.g., a parameter sweep) from one script:

```bash
#SBATCH --array=0-4
#SBATCH --output=run-%A_%a.out     # %A = array job ID, %a = task index
```

Inside the script, `$SLURM_ARRAY_TASK_ID` tells each task which case it is. This is useful later for sweeping, say, Q_CO for 29P.

## 1.9 Interactive jobs

Interactive jobs give you a shell on a compute node, which is the right way to test and debug before writing a batch script.

**Preferred: `salloc`**

```bash
salloc -N1 -n4 -p gpu2 --gres=gpu:tesla:2 --time=01:00:00
```

You land on a compute node once it's allocated. Type `exit` to give it back. Always set `--time` so a forgotten session doesn't hold GPUs for 2 days.

**Legacy: `srun --pty`.** Since March 2023 this needs a module first:

```bash
module load slurm/auhpc
srun -N1 -n4 --pty /bin/bash
```

(This change affects only *interactive* `srun`. Using `srun` inside an `sbatch` script to launch MPI tasks is normal, as in Section 2.6.)

**HPC staff's recommended workflow:** get software working on the login node → open an interactive job → run each step manually, fixing errors and writing down every fix → put those exact steps into a batch script → confirm it runs in batch.

## 1.10 GPU jobs

All Easley GPU nodes have **NVIDIA Tesla T4** cards (16 GB, ~15 GB usable; Turing architecture, **compute capability 7.5**).

GPUs are requested with `--gres`:

```bash
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:tesla:2       # up to 2 on gpu2, up to 4 on gpu4
```

**Quick GPU check** (inside an interactive GPU session):

```bash
salloc -N1 -p gpu2 --gres=gpu:tesla:1 --time=00:30:00
module load cuda11.0/toolkit      # ⚠ or newer version from `module avail cuda`
nvidia-smi
```

You should see a `Tesla T4` with ~15109 MiB of memory.

**If instead you get `Failed to initialize NVML: Driver/library version mismatch`,** that node's NVIDIA libraries are out of date with its driver. The workaround in `menura_env.sh` (Section 2.2) handles it; see Section 2.10 for the details. Always run `nvidia-smi` on a GPU node before trusting it with a long job.

---

# Part 2 — Menura on Easley

## 2.1 The key mismatch: Menura's defaults vs. Easley's hardware

Before anything else, understand these mismatches. They drive every Menura-specific step below.

| Menura (as shipped) | Easley reality | What we do |
|---|---|---|
| Makefile builds for **sm_35, sm_61, sm_70** (K80, P100, V100) | GPUs are **T4 = sm_75** | Add `sm_75` to the `nvcc` flags (Section 2.3). Without it, kernels may fail to launch or be JIT-compiled at startup. |
| Default MPI grid **4 × 4 = 16 ranks**, **one GPU per rank** | Max **4 GPUs per node**; only 26 T4s campus-wide, shared | Shrink the grid to 2 × 1 or 2 × 2 (Section 2.4). |
| GPU picked from `SLURM_LOCALID`; ranks launched with `srun` | Easley's OpenMPI can't be launched by `srun`, and under `mpirun` every rank sees `SLURM_LOCALID=0` | Launch with `mpirun` and the `gpu_bind.sh` wrapper (Sections 2.2, 2.6). |
| Developed and benchmarked on V100s | T4 has ~⅓ the memory bandwidth and half the processors of a V100 | Expect runs roughly 2–3× slower per GPU than V100 numbers in Behar et al. (2022). Menura is entirely single precision (`float`), so the T4's weak double-precision speed does **not** matter. |
| Host code needs **C++11** (bundled `cnpy` library) | Default system compiler is **GCC 4.8.5**, which defaults to C++98 and has a broken `std::regex` | Load GCC 9.3.0 and add `-std=c++11` to the Makefile (Sections 2.2–2.3). |

Two more things to keep in mind:
- **All configuration is compile-time.** Changing any physics or grid parameter means editing `parameters.h` and re-running `make`. Every run therefore needs its own copy of the executable *and* the `parameters.h` that built it, otherwise you can't tell later what a run actually used.
- **Memory per GPU is ~15 GB.** The particle pool (`pool_size_cst`) and the per-rank grid must fit in that. If a run dies with a CUDA out-of-memory error, either reduce particles per cell or spread the domain over more ranks.

## 2.2 One-time setup

On Easley:

```bash
# Project layout in home (backed up)
mkdir -p ~/comet-plasma/{menura_source,builds,slurm,analysis}

# Personal scratch area for runs
mkdir -p /scratch/$USER/menura_runs      # ⚠ verify scratch layout
```

From your laptop, copy the Menura source up (or `git clone` the project repo on Easley if it's on GitHub):

```bash
rsync -avP ~/Projects/comet-plasma/menura_source/ easley:~/comet-plasma/menura_source/
```

**Create an environment file** so every build and job loads the same modules. Save as `~/comet-plasma/menura_env.sh`:

```bash
# Modules for building and running Menura on Easley.
# Load order matters: gcc FIRST, then cuda, then openmpi.
module purge
module load slurm                    # purge also removes Slurm (sbatch, squeue, srun); put it back
module load gcc/9.3.0                # newest GCC that CUDA 11.0 supports
module load cuda11.0/toolkit         # compute capability 7.5 needs CUDA >= 10
module load openmpi/<version>        # ⚠ exact name from `module avail openmpi`; the build that worked lives in /tools/openmpi-4.1.6

# If OpenMPI was built against the system GCC 4.8.5, make mpic++ use GCC 9.3.0 instead.
# Safe for Menura, which only uses MPI's C interface.
export OMPI_CXX=$(which g++)

# Work around GPU nodes where the cluster's NVIDIA library link is out of date
# (symptom: "Failed to initialize NVML: Driver/library version mismatch"; see Section 2.10).
# Does nothing on the login node or on healthy GPU nodes.
if [ -r /proc/driver/nvidia/version ]; then
  kver=$(sed -n 's/.*Kernel Module *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
  lver=$(basename "$(readlink -f /cm/local/apps/cuda/libs/current 2>/dev/null)")
  # Only act if both versions are known (some nodes, e.g. nova_gpu, have no such link)
  if [ -n "$kver" ] && [ -n "$lver" ] && [ "$kver" != "$lver" ]; then
    echo "NVIDIA driver $kver != linked libs $lver; dropping stale lib path"
    export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/cm/local/apps/cuda/libs/current' | paste -sd: -)
  fi
fi

echo "Loaded modules:"; module list 2>&1
echo "mpic++ uses: $(mpic++ --version | head -1)"
```

Then load it before every build, and from inside every job script, with:

```bash
source ~/comet-plasma/menura_env.sh
```

It must be **`source`d**. Running it as `bash menura_env.sh` or `./menura_env.sh` loads the modules in a subshell that disappears when the script ends, leaving your terminal on the system GCC 4.8.5. Check the last line it prints: `mpic++` should report GCC 9.3.0.

**Compatibility notes:**
- **CUDA vs. GCC:** each CUDA version supports only a range of GCC versions (CUDA 11.0 supports up to GCC 9). If `nvcc` complains about an unsupported host compiler, load an older `gcc` module.
- **Launch with `mpirun`, not `srun`.** Easley's `openmpi/4.1.6` was built without Slurm's PMI support, so `srun ./menura` dies in `MPI_Init` with `OMPI was not built with SLURM's PMI support` (confirmed December 2026 on `nova_gpu`). `mpirun` inside a batch job still gets its node list and task count from Slurm, so nothing else changes. For more than one rank, wrap the executable in `gpu_bind.sh` (Section 2.6) so each rank gets its own GPU. (`srun --mpi=list` shows Slurm's MPI plugins. If `pmix` is listed, `srun --mpi=pmix` may work, but it's untested here, and `mpirun` is the reliable choice.)
- **CUDA-aware MPI is required for more than one rank.** Menura's MPI calls send GPU-resident buffers directly, and Behar et al. (2022) state it uses a CUDA-aware MPI. Check with `ompi_info --parsable --all 2>/dev/null | grep mpi_built_with_cuda_support:value`. Single-rank (1 × 1) runs don't exchange data, so they work either way.

  ⚠ **Status, December 2026: `openmpi/4.1.6` reports `false`.** Multi-rank runs (2 × 1, 2 × 2, …) will crash at the first exchange with this module. Until it's resolved, use 1 × 1 runs only. The options being pursued, in order: (1) look for another OpenMPI module with CUDA support (`module spider openmpi`, then check each with `ompi_info`); (2) ask hpcadmin@auburn.edu for a CUDA-aware OpenMPI 4.1.x built against `cuda11.0/toolkit`, with a matching UCX; (3) build our own in `$HOME` with `./configure --with-cuda=...`. Update this note with the outcome.

## 2.3 Building Menura for the T4 GPUs

Building on the login node is fine.

```bash
source ~/comet-plasma/menura_env.sh
cd ~/comet-plasma/menura_source/menura
```

**1. Add the T4 architecture to the Makefile.** Open `Makefile` and find the `nvcc` architecture flags (lines containing `-gencode` or `-arch`). Add:

```make
-gencode arch=compute_75,code=sm_75
```

You can delete the sm_35/sm_61/sm_70 entries to speed up compiling. Keep sm_70 if you also plan to run on V100s elsewhere. Note that CUDA 12 and later drop sm_35 entirely, so if you load a newer CUDA module the sm_35 line will cause an error and must go.

**Also set the C++ standard and optimization.** The shipped Makefile passes no flags at all to the host compiler (`CFLAGS=# no option`), and the bundled `cnpy` library needs C++11. Edit the two flag lines to read:

```make
CFLAGS=-std=c++11 -O2
NFLAGS=-std=c++11 -gencode arch=compute_75,code=sm_75
```

(Add back any other `-gencode` entries you chose to keep.) Without `-std=c++11` the build fails in `src/cnpy.cpp` with errors about `shared_ptr`, `regex` and `to_string` (Section 2.9).

**2. Set the MPI grid and physics** in `parameters.h` (Section 2.4 and tutorial `B_menura_guide/03_configuration_parameters.md`). For a comet run:

```c
solid_body_cst = false
dipole_cst     = false
inject_pla_cst = true
```

**3. Build:**

```bash
mpic++ --version      # must report GCC 9.3.0 — if it says 4.8.5, see Section 2.2
make clean
make
ls -l menura          # the executable
```

**4. Archive the build with its parameters.** This is how you keep track of what each run used:

```bash
BUILD=~/comet-plasma/builds/29P_quiescent_2x2_$(date +%Y%m%d)
mkdir -p $BUILD
cp menura src/parameters.h Makefile $BUILD/     # parameters.h lives in src/
module list 2>&1 > $BUILD/modules.txt
```

## 2.4 Choosing the MPI decomposition

Menura splits the domain in the y–z plane into `mpi_nb_proc_y_cst × mpi_nb_proc_z_cst` tiles, one MPI rank per tile and one GPU per rank. **The Slurm task count and GPU count must match that product exactly.**

| Use | `y × z` | Ranks/GPUs | Slurm request |
|---|---|---|---|
| Smoke test | 1 × 1 | 1 | `-p gpu2`, 1 node, `--ntasks=1`, `--gres=gpu:tesla:1` |
| Small runs | 2 × 1 | 2 | `-p gpu2`, 1 node, `--ntasks-per-node=2`, `--gres=gpu:tesla:2` |
| **Recommended production** | **2 × 2** | **4** | `-p gpu4`, 1 node, `--ntasks-per-node=4`, `--gres=gpu:tesla:4` |
| Production (alternative) | 2 × 2 | 4 | `-p gpu2`, **2 nodes**, `--ntasks-per-node=2`, `--gres=gpu:tesla:2` |
| Large (hard to schedule) | 4 × 2 | 8 | `-p gpu2`, 4 nodes × 2 GPUs |

Notes:
- `gpu4` has only 2 nodes, so a 4-GPU single-node job may wait. The 2 × `gpu2` alternative is often easier to schedule but adds inter-node communication.
- The grid size along y and z must divide evenly by the number of ranks in that direction. ⚠ **Verify** against the checks in `pre_checks()` (`utils.h`).
- `--gres` is **per node**, so for 2 nodes × 2 GPUs you write `--gres=gpu:tesla:2`, not 4.

## 2.5 Interactive smoke test

Do this before any batch run, with a 1 × 1 build and a tiny grid and few iterations. Build it in the separate `menura_smoke/` source tree, as in Section 2.5.1, Step 2. The same smoke build works for both the interactive and batch tests.

```bash
salloc -N1 -n1 -p gpu2 --gres=gpu:tesla:1 --mem=16G --time=00:30:00

# now on a compute node:
source ~/comet-plasma/menura_env.sh
nvidia-smi                                   # confirm a T4 is visible

RUN=/scratch/$USER/menura_runs/smoketest
mkdir -p $RUN/products/HK $RUN/products/probes
cp ~/comet-plasma/builds/<smoketest_build>/{menura,parameters.h} $RUN/
cd $RUN

mpirun -np 1 ./menura                        # not srun: Easley's OpenMPI lacks Slurm PMI support
ls products/ products/HK
exit
```

**Success looks like:** the code runs past the `pre_checks()`, prints iteration progress, and writes `*_it000_rank_0_0.npy` files plus house-keeping files in `products/HK`.

Then repeat with a 2 × 1 build on 2 GPUs to confirm that the MPI ranks see each other and each picks a different GPU (check `nvidia-smi` in a second terminal, or the Menura log).

### 2.5.1 Batch smoke test (when no GPU is free)

GPU nodes are often busy, and `salloc` makes you sit at the terminal until one frees up. The better approach is to submit the smoke test as a small batch job and let Slurm run it whenever a slot opens. Short, 1-GPU jobs are the easiest for Slurm's backfill scheduler to slot into gaps, so they usually start well before the queue length suggests.

Menura can't be tested on a laptop. Its solver is CUDA-only and needs an NVIDIA GPU, which MacBooks don't have.

**Step 1 — Look for a single free GPU (optional).** `sinfo -t idle` only lists completely idle nodes. A `gpu2` node marked `mix` may still have one T4 free.

```bash
sinfo -p gpu2,gpu4 -N -o "%N %T %G"     # 'mix' nodes may have a spare GPU
squeue -p gpu2,gpu4 -o "%N %b %u %L"     # GPUs in use (%b) and time left (%L)
```

**Step 2 — Make a tiny smoke-test build.** Every source file does `#include "parameters.h"`, so the compiler always reads `src/parameters.h`. Creating a `parameters_smoketest.h` and pointing the Makefile at it does nothing. Instead, keep the smoke test in its own copy of the source tree so it can never overwrite production settings:

```bash
cp -r ~/comet-plasma/menura_source/menura ~/comet-plasma/menura_source/menura_smoke
```

(Alternatively, follow the author's convention of named parameter files, like the shipped `src/parameters_dipole.h`: save production settings as `src/parameters_production.h`, copy `src/parameters_smoketest.h` over `src/parameters.h`, build, and copy production back afterwards. This works but makes it easy to forget which config is active.)

The copy brings along the Makefile edits from Section 2.3 (`sm_75`, `-std=c++11`), so no further Makefile changes are needed. Keep in mind that the two trees are independent: a change to Menura's **code** (not its parameters), such as the particle-dump fix needed for restarts, has to be made in both, or re-copied.

In `menura_smoke/src/parameters.h`, shrink the problem so it fits easily in memory and finishes in a minute or two:

```c
const int len_x_cst = 100;
const int len_y_cst = 50;
const int len_z_cst = 50;
const int mpi_nb_proc_y_cst = 1;
const int mpi_nb_proc_z_cst = 1;
const int nb_part_node_cst = 10;
const int nb_it_max_cst = 20;
const int rate_save_t_cst = 10;        // must divide nb_it_max_cst and len_x_cst
const int rate_save_field_cst = 10;    // so field files are actually written
```

Shrinking the box may also squeeze the default dipole obstacle (`r_obs`), so treat this as a test of the build, GPU and I/O, not of the physics. Build it as in Section 2.3, then archive it:

```bash
source ~/comet-plasma/menura_env.sh
cd ~/comet-plasma/menura_source/menura_smoke && make clean && make
SMOKE=~/comet-plasma/builds/smoketest_$(date +%Y%m%d)
mkdir -p $SMOKE && cp menura src/parameters.h Makefile $SMOKE/
```

**Step 3 — Create the job script** `~/comet-plasma/slurm/smoke.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=menura_smoke
#SBATCH --partition=gpu2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:tesla:1
#SBATCH --mem=8G
#SBATCH --time=00:10:00                # keep it short: short jobs start sooner
#SBATCH --output=%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<you>@auburn.edu
##SBATCH --exclude=node701             # uncomment to avoid a known-bad node (Section 2.10)

BUILD_DIR=$HOME/comet-plasma/builds/smoketest_YYYYMMDD   # <-- set to your smoke build

source $HOME/comet-plasma/menura_env.sh
echo "Node: $(hostname)"
nvidia-smi                                                 # must show a Tesla T4

RUN=/scratch/$USER/menura_runs/smoke_$SLURM_JOB_ID
mkdir -p $RUN/products/HK $RUN/products/probes
cp $BUILD_DIR/menura $BUILD_DIR/parameters.h $RUN/
cd $RUN

mpirun -np 1 ./menura              # not srun: Easley's OpenMPI lacks Slurm PMI support (Section 2.2)

echo "---- output files ----"
ls -R products | head -40
```

**Step 4 — Submit, and optionally hedge across partitions.**

```bash
cd ~/comet-plasma/slurm
sbatch smoke.sbatch                 # gpu2
sbatch -p gpu4 smoke.sbatch         # optional second copy on gpu4
squeue -u $USER                     # both show PD (pending) until one starts
squeue --start -j <jobid>           # Slurm's estimated start time
scancel <jobid>                     # cancel whichever copy is still pending once the other starts
```

You don't need to stay logged in. The `--mail-type=END,FAIL` line emails you when the job finishes.

**Step 5 — Check the result** in `~/comet-plasma/slurm/menura_smoke-<jobid>.out`:

| You should see | If it's missing |
|---|---|
| `nvidia-smi` table showing a Tesla T4 | GPU not allocated, or a driver mismatch (Sections 1.10, 2.10) |
| Menura's parameter printout and iteration progress up to 20 | Read the error. Usual suspects: missing `sm_75`, wrong module environment, `pre_checks()` failing (Section 2.9) |
| `.npy` files under `products/` (e.g. `*_it000_rank_0_0.npy`, `*_it010_*`) and files in `products/HK` | Check `rate_save_field_cst`, and that the run reached those iterations |

Once this passes, move on to the 2 × 1 test (two ranks on one `gpu2` node), then to production builds.

**If the GPU partitions stay jammed:**
- Run `my_capacity` to see whether the group has priority (PI or department) GPU capacity.
- Try the older Tesla K80s on the `nova_gpu` partition (Section 2.5.2).
- Submitting outside working hours (evenings, weekends) usually helps.

### 2.5.2 Smoke test on the Nova K80 nodes (`nova_gpu`)

The `nova_gpu` partition has two older nodes with **Tesla K80** cards. They're often less contested than `gpu2`/`gpu4`, which makes them handy for answering "does Menura build and run?" while the T4s are busy.

**What this test can and can't tell you:**

| Good for | Not good for |
|---|---|
| Confirming the build, modules, MPI launch, GPU selection and `.npy` output all work | Timing. A K80 is roughly 2–3× slower than a T4 for Menura, so iteration times don't carry over |
| Getting unstuck while the T4 queues are full | Production runs. The K80 (Kepler, 2014) is deprecated in CUDA 11 and unsupported from CUDA 12 |
| | Testing the T4 build. The K80 needs a different GPU architecture flag, so a T4-only build won't run here (and vice versa) |

**K80 facts that matter:**
- Compute capability **3.7** (`sm_37`), versus 7.5 for the T4.
- Each K80 board holds **two GPUs**, and Slurm and `nvidia-smi` treat each as a separate device with about **12 GB** of memory. That's plenty for the smoke test but less than a T4's 15 GB, so a production-sized tile won't fit.
- The NVIDIA 470 driver branch is the last to support the K80. These nodes are probably the reason the cluster's `/cm/local/apps/cuda/libs/current` link points to 470 (Section 2.10). Here, that version is correct, and the check in `menura_env.sh` leaves it alone.

**Step 1 — Check that you can use the partition.** `nova_gpu` may belong to a specific group (the name suggests it was bought by a research group), in which case jobs from other accounts are refused or preemptible.

```bash
sinfo -p nova_gpu -N -o "%N %T %G"      # nodes, state, and the exact GPU resource name
sacctmgr show assoc user=$USER format=account,partition   # partitions your account can use
```

If `sinfo` shows nothing, or submission fails with `Invalid account or account/partition combination`, the partition isn't open to us. Ask hpcadmin@auburn.edu whether community access is allowed.

✅ **Verified December 2026:** our account can submit to `nova_gpu`, and `--gres=gpu:tesla:1` works. The 1 × 1 smoke test (job 5781227, `node921`, driver 470.141.03) ran all 20 iterations in about 9 s and wrote the expected fields, particle dump and `parameters.txt`. Launch with `mpirun`, not `srun` (Section 2.2).

Note the GPU name `sinfo` prints in the `%G` column (for example `gpu:tesla:4` or `gpu:k80:4`). The job script below assumes `gpu:tesla`; change it to match.

**Step 2 — Build the smoke test for both GPU types.** Add the K80 architecture to the smoke tree's Makefile, alongside the T4 one. The result is a single executable that runs on either GPU, so you don't need a third source tree:

```make
NFLAGS=-std=c++11 -Wno-deprecated-gpu-targets -gencode arch=compute_37,code=sm_37 -gencode arch=compute_75,code=sm_75
```

`-Wno-deprecated-gpu-targets` silences CUDA 11.0's warning that `sm_37` will be removed. It's a warning, not an error. Only make this change in `menura_smoke/`; the production tree should stay T4-only. Then rebuild and archive under a new name:

```bash
source ~/comet-plasma/menura_env.sh
cd ~/comet-plasma/menura_source/menura_smoke && make clean && make
SMOKE=~/comet-plasma/builds/smoketest_k80t4_$(date +%Y%m%d)
mkdir -p $SMOKE && cp menura src/parameters.h Makefile $SMOKE/
```

If `nvcc` says `Unsupported gpu architecture 'compute_37'`, a CUDA 12 module has been loaded. Go back to `cuda11.0/toolkit`.

**Step 3 — Create the job script** `~/comet-plasma/slurm/smoke_nova.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=menura_smoke_nova
#SBATCH --partition=nova_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:tesla:1             # ⚠ match the name from `sinfo -p nova_gpu -o "%G"`
#SBATCH --mem=8G
#SBATCH --time=00:15:00                # a bit longer than the T4 test; K80s are slower
#SBATCH --output=%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<you>@auburn.edu

BUILD_DIR=$HOME/comet-plasma/builds/smoketest_k80t4_YYYYMMDD   # <-- set to your K80+T4 build

source $HOME/comet-plasma/menura_env.sh
echo "Node: $(hostname)"
cat /proc/driver/nvidia/version | head -1                      # expect a 470.x driver
nvidia-smi                                                     # should show a Tesla K80

RUN=/scratch/$USER/menura_runs/smoke_nova_$SLURM_JOB_ID
mkdir -p $RUN/products/HK $RUN/products/probes
cp $BUILD_DIR/menura $BUILD_DIR/parameters.h $RUN/
cd $RUN

mpirun -np 1 ./menura              # not srun: Easley's OpenMPI lacks Slurm PMI support (Section 2.2)

echo "---- output files ----"
ls -R products | head -40
```

**Step 4 — Submit and check.**

```bash
cd ~/comet-plasma/slurm
sbatch smoke_nova.sbatch
squeue -u $USER
```

Check `menura_smoke_nova-<jobid>.out` against the table in Section 2.5.1, Step 5, but expect a **Tesla K80** in the `nvidia-smi` table and a 470-series driver.

Because the build includes both architectures, you can submit the T4 smoke test (Section 2.5.1) at the same time with the same `BUILD_DIR`, and `scancel` whichever one is still pending once the other starts.

**If it fails on the K80 but you haven't tried a T4 yet**, don't assume the code is broken. `no kernel image is available for execution on the device` means `sm_37` is missing from the build. A crash in a CUDA library call can be a Kepler-specific limitation that doesn't affect the T4s; note it here and move on to the T4 test.

### 2.5.3 Stress test: longer 1 × 1 runs on `nova_gpu`

The smoke test only proves Menura starts. A stress test runs long enough to show what a real run does over time. It runs on a single GPU, so it doesn't need CUDA-aware MPI (Section 2.2), and it works on `nova_gpu`, `gpu2` or `gpu4`.

**What it should tell you:**
- **Stability:** does the run reach the end without NaNs or a crash?
- **Particle pool:** does the `% of the particle pool used` line level off, or keep climbing as cometary ions are injected? Over 100% means the pool overflows.
- **Steady state:** the solar wind crosses the box in roughly `len_x × dX / v_obs` time units, about 400 iterations for a 200-cell box. Several crossings are needed before the flow settles.
- **Cost:** seconds per iteration, GPU memory used, and output size on disk.

**Run it in two stages:**

| Stage | Tile (`len_x × len_y × len_z`) | `nb_part_node_cst` | `nb_it_max_cst` | GPU memory (est.) | K80 wall time (est.) |
|---|---|---|---|---|---|
| A — longer run | 200 × 100 × 100 | 20 | 2000 | measured 2377 MiB | **measured ~4.1 h** (7.2 s/iteration); request 5 h |
| B — production-sized tile | 400 × 100 × 100 (Menura default) | 40 | **200** | ~7–8 GB | ~1.5–2 h (rough; ~4× Stage A's particles); request 3 h |

✅ **Stage A result, December 2026 (job 5781449, `node921`, K80):** ran stably for 4 h and was stopped by the time limit at iteration 1960 of 2000, needing about 5 more minutes. GPU memory stayed flat at 2377 MiB with 100% utilization. The particle pool settled at 68% by iteration 370, close to one box-crossing time, and stayed there, so there's no overflow risk at this size. Speed was 6.5 s/iteration around iteration 400, drifting up to 7.4 s/iteration and levelling off. The pre-run estimate of 1–2 h was too optimistic by more than 2×; the K80 is much slower for Menura than scaling suggested, so T4 timings must be measured, not extrapolated.

Stage B is cut to 200 iterations: its purpose is memory fit, stability and seconds per iteration at the production tile size, which 200 iterations show. A full run would take many hours on a K80.

Run Stage B only after Stage A finishes cleanly. Stage B's tile is what each GPU gets in the 2 × 2 production layout, so it shows whether that load fits and stays stable. The K80 (~11.4 GB per GPU) can hold it, but its timings don't carry over to the T4s. The wall-time estimates scale from the smoke test and are rough; Menura prints a running `remaining:` estimate, so use the first real log to correct them.

**Step 1 — Check the partition's time limit.**

```bash
sinfo -p nova_gpu -o "%P %l"      # maximum wall time allowed
```

**Step 2 — Configure and build.** Use the `menura_smoke/` tree, which already builds for both K80 and T4. In `src/parameters.h`, set (Stage A shown):

```c
const int len_x_cst = 200;
const int len_y_cst = 100;
const int len_z_cst = 100;
const int mpi_nb_proc_y_cst = 1;        // back to 1 if you changed it for the 2 x 1 test
const int mpi_nb_proc_z_cst = 1;
const int nb_part_node_cst = 20;
const int nb_it_max_cst = 2000;
const int rate_save_t_cst = 10;         // must divide nb_it_max_cst and len_x_cst
const int rate_save_field_cst = 200;    // 10 field snapshots over the run
```

Leave the comet settings from Section 2.3 in place (`inject_pla_cst true`, `solid_body_cst false`, `dipole_cst false`). Then build and archive:

```bash
source ~/comet-plasma/menura_env.sh
cd ~/comet-plasma/menura_source/menura_smoke && make clean && make
STRESS=~/comet-plasma/builds/stress_A_200x100x100_$(date +%Y%m%d)
mkdir -p $STRESS && cp menura src/parameters.h Makefile $STRESS/
```

**Step 3 — Job script** `~/comet-plasma/slurm/stress_nova.sbatch`. This is the Nova smoke script with more time and memory, plus a background log of GPU use:

```bash
#!/bin/bash
#SBATCH --job-name=menura_stress_nova
#SBATCH --partition=nova_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:tesla:1
#SBATCH --mem=16G                      # host copies of particles and fields
#SBATCH --time=04:00:00                # Stage A; use ~08:00:00 for Stage B
#SBATCH --output=%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<you>@auburn.edu

BUILD_DIR=$HOME/comet-plasma/builds/stress_A_200x100x100_YYYYMMDD   # <-- set to your build

source $HOME/comet-plasma/menura_env.sh
echo "Node: $(hostname)"
nvidia-smi

RUN=/scratch/$USER/menura_runs/stress_$SLURM_JOB_ID
mkdir -p $RUN/products/HK $RUN/products/probes
cp $BUILD_DIR/menura $BUILD_DIR/parameters.h $RUN/
cd $RUN

# Record GPU utilization and memory every 60 s while Menura runs
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
           --format=csv -l 60 > gpu_usage.csv &
SMI_PID=$!

/usr/bin/time -v mpirun -np 1 ./menura 2> time_v.txt
kill $SMI_PID

echo "---- summary ----"
grep -E "Elapsed \(wall clock\)|Maximum resident" time_v.txt
du -sh products
ls products | wc -l
```

**Step 4 — Submit and monitor.**

```bash
cd ~/comet-plasma/slurm && sbatch stress_nova.sbatch
tail -f menura_stress_nova-<jobid>.out                  # once running
```

**Step 5 — What to look for in the log:**

| Check | Healthy | Worry if |
|---|---|---|
| `% of the particle pool used` | Levels off below ~90% | Keeps climbing toward 100%; then raise the `1.2` factor in `pool_size_cst` or lower `nb_part_add_pla_cst` |
| `elapsed run time` / `remaining:` | Steady seconds per iteration | Iterations get steadily slower, which points to particle growth |
| Run completes | Reaches `nb_it_max_cst` | Stops early with an error, or field values go NaN in the outputs |
| `gpu_usage.csv` | High `utilization.gpu`; `memory.used` flat | Memory climbing over time |
| `du -sh products` | Use it to size scratch and copy-back for production | |

Then plot the density snapshots with notebook `C_notebooks/01_loading_and_visualizing_fields.ipynb` to check the flow looks sensible over time.

Record the measured seconds per iteration, peak GPU memory and output size here. They're the starting point for sizing the T4 production jobs.

## 2.6 The production Slurm script

Two files go in `~/comet-plasma/slurm/`.

### GPU-binding wrapper: `gpu_bind.sh`

Menura picks its GPU from `SLURM_LOCALID` (in `src/utils.h`). On Easley, ranks have to be started with `mpirun` (Section 2.2), and every rank `mpirun` starts inherits the batch script's own `SLURM_LOCALID`, which is always `0`. Without this wrapper, **every rank would use GPU 0** while the other GPUs sat idle, or ran out of memory. The wrapper overwrites the variable with OpenMPI's per-node rank number, so rank 0 gets GPU 0, rank 1 gets GPU 1, and so on:

```bash
#!/bin/bash
# gpu_bind.sh — give each MPI rank its own GPU.
# Under mpirun every rank inherits SLURM_LOCALID=0 from the batch script,
# so overwrite it with OpenMPI's node-local rank whenever that is set.
if [ -n "$OMPI_COMM_WORLD_LOCAL_RANK" ]; then
    export SLURM_LOCALID=$OMPI_COMM_WORLD_LOCAL_RANK
fi
exec "$@"
```

Check it worked: each rank prints `| Setting device number N`, and you should see 0, 1, 2, 3 for a 4-rank job, not four 0s.

```bash
chmod +x ~/comet-plasma/slurm/gpu_bind.sh
```

### Job script: `menura_gpu4.sbatch`

Set up for a 2 × 2 run on one `gpu4` node.

```bash
#!/bin/bash
#SBATCH --job-name=menura_29P
#SBATCH --partition=gpu4               # or gpu2 with --nodes=2 (see Section 2.4)
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4            # = mpi_nb_proc_y_cst * mpi_nb_proc_z_cst
#SBATCH --gres=gpu:tesla:4             # GPUs PER NODE, one per rank
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G                     # default on gpu4 is only 15 GB
#SBATCH --time=0-12:00:00              # start short; lengthen once you have timings
#SBATCH --output=%x-%j.out             # %x = job name, %j = job ID
#SBATCH --error=%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=<you>@auburn.edu

set -euo pipefail

# ---- user settings -------------------------------------------------------
BUILD_DIR=$HOME/comet-plasma/builds/29P_quiescent_2x2_YYYYMMDD   # compiled menura + parameters.h
RESULTS_DIR=$HOME/comet-plasma/results
# --------------------------------------------------------------------------

source $HOME/comet-plasma/menura_env.sh

# Fresh scratch directory per job
RUN_DIR=/scratch/$USER/menura_runs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}
mkdir -p $RUN_DIR/products/HK $RUN_DIR/products/probes
cp $BUILD_DIR/menura $BUILD_DIR/parameters.h $RUN_DIR/
cd $RUN_DIR

# Provenance: record exactly what ran where
{
  echo "Job:        $SLURM_JOB_ID ($SLURM_JOB_NAME)"
  echo "Nodes:      $SLURM_JOB_NODELIST"
  echo "Tasks:      $SLURM_NTASKS"
  echo "Build dir:  $BUILD_DIR"
  echo "Started:    $(date)"
  module list 2>&1
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
} > run_info.txt

# Launch: one MPI rank per GPU. mpirun reads the node list and task count from Slurm.
# (Not srun: Easley's openmpi/4.1.6 has no Slurm PMI support; see Section 2.2.)
mpirun -np $SLURM_NTASKS $HOME/comet-plasma/slurm/gpu_bind.sh ./menura

echo "Finished: $(date)" >> run_info.txt

# Copy results back to home (scratch is purged after 30 days and not backed up)
mkdir -p $RESULTS_DIR
rsync -a $RUN_DIR/ $RESULTS_DIR/$(basename $RUN_DIR)/
```

Submit and watch it:

```bash
cd ~/comet-plasma/slurm
sbatch menura_gpu4.sbatch
squeue -u $USER
squeue --start -j <jobid>       # estimated start time while pending
tail -f menura_29P-<jobid>.out  # once running
```

**Variant for 2 × `gpu2` nodes:** change only these lines:

```bash
#SBATCH --partition=gpu2
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:tesla:2
#SBATCH --mem=64G
```

**About the `rsync` at the end:** Menura output can be large. Check total output size after the first real run. If it is many GB, keep the bulky snapshots on scratch, copy only what you need, and move the rest with Globus.

## 2.7 Monitoring, outputs, and restarts

**While running:**

```bash
squeue -u $USER                               # state and elapsed time
scontrol show job <jobid>                     # nodes, limits, reason if pending
ls -lt /scratch/$USER/menura_runs/<run>/products | head
```

To check GPU use on a running job, SSH to the node listed by `squeue` (normally allowed while your job runs there; ⚠ **verify**) and run `nvidia-smi`. GPU utilization should be high. Near-0% means a rank is idle or two ranks share one GPU.

**Outputs** follow `fieldname_it{NNN}_rank_{Y}_{Z}.npy` (e.g. `dens_it100_rank_1_0.npy`), plus house-keeping files in `products/HK` and probe data in `products/probes`. Tutorial `B_menura_guide/05_analyzing_outputs.md` and notebook `C_notebooks/01_loading_and_visualizing_fields.ipynb` show how to stitch the rank tiles back together.

**Wall time and restarts.** If a run needs longer than you can reliably get (or is preempted), use Menura's restart procedure (tutorial `B_menura_guide/04_running_and_monitoring.md`). The general pattern on Easley:
1. Run segment 1 with enough wall time to reach a restart dump.
2. Submit segment 2 to start after segment 1 succeeds:
   ```bash
   JOB1=$(sbatch --parsable segment1.sbatch)
   sbatch --dependency=afterok:$JOB1 segment2.sbatch
   ```
3. Segment 2 must run **in the same scratch directory** so it finds the restart files. Point `RUN_DIR` at the existing directory instead of creating a new one.

**First-run timing.** Record wall time per iteration from your first real job (the HK files include throughput; see notebook `C_notebooks/02_house_keeping_diagnostics.ipynb`). Then size `--time` for future runs at about 1.3× the expected runtime. Shorter requests generally start sooner.

## 2.8 Analyzing results (Python on Easley)

Two options:

**A. Copy results to your laptop** and use the tutorial notebooks there. This is simplest for small runs. On your Mac (GlobalProtect connected), check the size first, then copy the whole run folder, which keeps `products/` beside the `parameters.h` and logs that built it:

```bash
ssh jwn0027@easley.auburn.edu du -sh /scratch/jwn0027/menura_runs/<run>
mkdir -p ~/Projects/comet-plasma/easley_runs
rsync -avP jwn0027@easley.auburn.edu:/scratch/jwn0027/menura_runs/<run>/ \
      ~/Projects/comet-plasma/easley_runs/<run>/
echo "easley_runs/" >> ~/Projects/comet-plasma/.gitignore     # keep outputs out of Git
```

For a multi-GB run, add `--exclude='particles_*'` to skip the particle dumps until you need them.

Then, in a copy of each notebook in `tutorials/C_notebooks/`, set `RUN_DIR = '../../easley_runs/<run>'`, the folder that contains `products/`. That is the only edit needed.

The notebooks were updated in December 2026 after the first Easley run exposed several problems. If you have an older copy, get the current one from the repository. The fixes:
- **`parameters.txt` is read with plain Python.** The old code used `np.recfromtxt`, which was removed in NumPy 2.0 (and swapping in `np.genfromtxt` fails with `'numpy.str_' object has no attribute 'decode'`).
- **Snapshot and particle iterations come from the files on disk.** Menura doesn't write `rate_save_field_cst` or `rate_save_particles_cst` to `parameters.txt`, so the old notebooks stopped with a `KeyError`. This also handles runs that stopped early.
- **The MPI grid and grid size come from `parameters.txt`.** Notebook 01 used to start with a hard-coded 4 × 4 grid.
- **House-keeping arrays are trimmed to the points actually written** (notebook 02). The arrays are sized for the full run, so a run stopped early used to show zero time and zero wall-clock time.
- **Vector house-keeping quantities are read as `(3, time)`,** which is how Menura stores `B_mean`, `rms_B`, `vel_part` and the rest. The old notebook assumed `(time, 3)` and plotted the wrong axis without any error.
- **Corrupt `B_mean` values are flagged and left out of the plot** (notebook 02). In the K80 stress run, 48 of 591 values, all in B_y, were garbage (from about ±11 up to 10³⁶), while `rms_B`, the particle counts and the field snapshots were all normal. This looks like a defect in Menura's GPU averaging, not physics. The notebook prints which save points it hid. ⚠ **Check** whether this also happens on the T4s.
- Notebook 03 stops with a clear message when a run has no particle files. Menura only writes them when a run reaches `nb_it_max_cst`.


**B. Analyze on Easley** for large outputs. Run Python in an interactive job, never heavy analysis on the login node:

```bash
salloc -N1 -n4 -p general --mem=32G --time=02:00:00
module load python      # ⚠ or anaconda — check `module avail python`
python -m venv ~/venvs/menura && source ~/venvs/menura/bin/activate   # first time only
pip install numpy matplotlib scipy jupyter
```

For Jupyter on a compute node, start `jupyter lab --no-browser --port=8888` there and tunnel from your laptop through the login node:

```bash
ssh -L 8888:<compute-node-name>:8888 <userid>@easley.auburn.edu
```

then open `http://localhost:8888`. ⚠ **Verify** that HPC policy allows this. If Easley offers a web portal such as Open OnDemand, use that instead.

**Use the tutorial notebooks, not the scripts in `menura_source/analysis/`.** Those scripts are the author's own working tools. They hard-code paths on his machines (`/home/etienneb/...`), try to fetch files from his supercomputer with `sshpass`, and import `own_tools` and `own_colours`, two personal modules that aren't in the repository or the tutorials. The `C_notebooks` were written from them to read Menura's output directly, with none of those dependencies.

## 2.9 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ssh` times out | VPN not connected | Connect GlobalProtect |
| `make` fails in `src/cnpy.cpp`: `This file requires ... ISO C++ 2011`, `'shared_ptr' in namespace 'std' does not name a type`, `'regex' is not a member of 'std'` | Compiling with the system GCC 4.8.5 and no C++11 flag | Load GCC 9.3.0 via `menura_env.sh` and add `-std=c++11` to `CFLAGS`/`NFLAGS` (Sections 2.2–2.3). Don't just add the flag with GCC 4.8: its `std::regex` compiles but fails at runtime when Menura reads `.npy` files (restarts, turbulence injection). |
| Error paths still show `/usr/include/c++/4.8.2` after loading `gcc/9.3.0` | Env file run instead of sourced; module name misspelled; loading OpenMPI swapped GCC out; or OpenMPI hard-wired to the system compiler | `source` the env file; check `module list`, `which g++`, `mpic++ --showme`; `export OMPI_CXX=$(which g++)` |
| `sbatch`/`squeue`/`srun`: command not found after sourcing `menura_env.sh` | `module purge` unloads the `slurm` module too | Make sure `module load slurm` follows `module purge` in the env file. Use plain `slurm`, not `slurm/auhpc`, which is only for interactive `srun` (Section 1.9). |
| `nvidia-smi`: `Failed to initialize NVML: Driver/library version mismatch` | Node's driver updated but the cluster's library link wasn't (Section 2.10) | `menura_env.sh` workaround; report the node to hpcadmin; avoid it with `--exclude=<node>` |
| `nvcc fatal: Unsupported gpu architecture 'compute_35'` (or `compute_37`) | CUDA 12+ dropped Kepler (K80) support | Remove sm_35/sm_37 from the Makefile, or use `cuda11.0/toolkit` for K80 builds (Section 2.5.2) |
| `sbatch: error: Invalid account or account/partition combination` on `nova_gpu` | Partition restricted to its owning group | Ask hpcadmin@auburn.edu about access; use `gpu2`/`gpu4` instead |
| `unsupported GNU version` from nvcc | GCC too new for loaded CUDA | Load an older `gcc` module |
| `no kernel image is available for execution on the device` | Not built for sm_75 | Add `-gencode arch=compute_75,code=sm_75`, rebuild |
| Startup warnings `unable to open mca_btl_openib: libosmcomp.so.3` and `UCX WARN UCP version is incompatible, required: 1.12, actual: 1.8` | OpenMPI was built against a newer UCX than the system's | Harmless for 1-rank runs. If a multi-rank run hangs or crashes at the first exchange, try `module avail ucx` for a newer UCX, or add `--mca pml ob1 --mca btl self,vader,tcp` to `mpirun` to bypass UCX |
| `-NNNNN % of the particle pool used` at iteration 0 | Counter not yet set at iteration 0 | Ignore; check that later iterations show a sensible percentage, and watch it climb in comet runs |
| Multi-rank run crashes (often `Segmentation fault`) at the first MPI exchange; 1 × 1 runs are fine | OpenMPI not CUDA-aware, so it can't read the GPU buffers Menura passes it | Check `ompi_info --all 2>/dev/null \| grep mpi_built_with_cuda_support`; see the status note in Section 2.2 |
| `OPAL ERROR: Unreachable in file pmix3x_client.c` / `OMPI was not built with SLURM's PMI support`, then `An error occurred in MPI_Init` | Menura launched with `srun`; Easley's OpenMPI can't be started that way | Launch with `mpirun -np <N>` instead (Section 2.2) |
| Every rank says it's rank 0; outputs overwrite each other | `srun` not talking to OpenMPI's PMI | Use `mpirun` (Section 2.2) |
| All ranks print `Setting device number 0` | Ranks inherited `SLURM_LOCALID=0` from the batch script under `mpirun` | Use the `gpu_bind.sh` wrapper (Section 2.6), which overwrites it per rank |
| Job log starts with `NVIDIA driver <x> != linked libs ;` (nothing after `libs`) | Older env file, run on a node with no `/cm/local/apps/cuda/libs/current` link (e.g. `nova_gpu`) | Harmless, but update the check in `menura_env.sh` to the current version (Section 2.2) |
| Build ignores your edited `parameters_<name>.h` | The source always includes `src/parameters.h`; the Makefile can't redirect it | Copy your file over `src/parameters.h`, or use a separate source tree (Section 2.5.1) |
| `cp: cannot stat 'parameters.h'` when archiving a build | `parameters.h` is in `src/`, not the top-level folder | `cp menura src/parameters.h Makefile $BUILD/` |
| `pre_checks()` fails at start | `products/HK` or `products/probes` missing, or grid doesn't divide by ranks | `mkdir -p` the dirs; check `parameters.h` grid vs. `mpi_nb_proc_*` |
| CUDA out of memory | Too many particles or cells per GPU (15 GB T4) | Reduce `pool_size_cst` / particles per cell, or use more ranks |
| Job killed at exactly the time limit | `--time` too short | Increase, or split with restarts |
| Job killed by OOM (host memory) | Default `--mem` is small (7 or 15 GB) | Set `--mem` explicitly |
| Job pending for a long time | GPU partitions busy | `squeue -t PD -p gpu4`; try `gpu2` with 2 nodes, or shorter `--time` |
| Job restarted from the beginning on its own | Preempted from a community partition | Use restarts; keep segments short |
| Results vanished | Scratch purged after 30 days without access | Copy results to home at the end of each job (script does this) |

When stuck, email **hpcadmin@auburn.edu** with the job ID, the job script, and the `.err` file.

## 2.10 Known node issue: NVIDIA driver/library mismatch

**Found December 2026 on `node701` (`gpu4`).** `nvidia-smi` failed with `Failed to initialize NVML: Driver/library version mismatch`. Any CUDA program, including Menura, would fail on such a node too, because the same mismatch affects `libcuda.so`.

**Cause.** The node's kernel driver had been updated to **535.54.03**, but the cluster manager's library link still pointed to the old **470.57.02** libraries from 2022:

```
/proc/driver/nvidia/version          → Kernel Module 535.54.03
/cm/local/apps/cuda/libs/current     → 470.57.02
```

The `cuda11.0/toolkit` module puts `/cm/local/apps/cuda/libs/current/lib64` on `LD_LIBRARY_PATH`, so programs load the old 470 libraries, which don't match the 535 driver. The correct 535.54.03 libraries were already installed in `/usr/lib64`; only the link was stale.

(The `gcc version 4.8.5` line in `/proc/driver/nvidia/version` is the compiler used to build the kernel module. It has nothing to do with your build environment.)

**How to diagnose it on any node:**

```bash
hostname
cat /proc/driver/nvidia/version                           # driver actually loaded
ls -l /cm/local/apps/cuda/libs/current                    # libraries the module links to
ls /usr/lib64/libnvidia-ml.so* /usr/lib64/libcuda.so*     # libraries installed with the driver
```

If the version numbers differ, it's this problem.

**Workaround.** Remove the stale directory from `LD_LIBRARY_PATH` *after* loading the CUDA module, so programs fall through to the matching libraries in `/usr/lib64`. `menura_env.sh` (Section 2.2) does this automatically, but only when the versions disagree. It prints a line saying so, which shows up in job output, so you can see which nodes are still affected. Once the admins fix the link, the check stops triggering and nothing needs undoing.

Don't hard-code a driver path into the env file or job scripts instead. When the admins fix the node, a hard-coded path becomes a new mismatch.

**Report it.** The workaround fixes our jobs, not anyone else's. Email hpcadmin@auburn.edu with the node name, the two version numbers, a note that the matching libraries are present in `/usr/lib64` and only the `current` link is stale, and a suggestion to check the other `gpu4` node. Until it's confirmed fixed, `--exclude=node701` is the safest option for production runs.

⚠ **Verify** whether the admins have fixed node701, and whether any other GPU nodes are affected. Update this section with what you find.

---

## Appendix — Command cheat sheet

```bash
# Connect (VPN first!)
ssh <userid>@easley.auburn.edu

# Environment
module avail cuda | openmpi | gcc
source ~/comet-plasma/menura_env.sh

# Build
cd ~/comet-plasma/menura_source/menura && make clean && make

# Interactive GPU test
salloc -N1 -n1 -p gpu2 --gres=gpu:tesla:1 --time=00:30:00

# Submit / monitor / cancel
sbatch menura_gpu4.sbatch
squeue -u $USER
squeue --start -j <jobid>
scontrol show job <jobid>
scancel <jobid>

# Resources
sinfo -p gpu2,gpu4
sinfo -t idle
checkquota
expiredfiles

# Transfer (from laptop)
rsync -avP easley:~/comet-plasma/results/<run>/ ./local_results/
```

## Acknowledging Easley in publications

Any paper or presentation that uses Easley should include an acknowledgement such as:

> This work was completed in part with resources provided by the Auburn University Easley Cluster.

Also send a short email to hpcadmin@auburn.edu when the work is published or presented. (Easley is separate from the Alabama Supercomputer Authority; don't mix them up in acknowledgements.)

---

## References

- Auburn HPC — Easley User's Guide: https://hpc.auburn.edu/hpc/docs/hpcdocs/build/html/easley/intro.html
  - Access: `.../easley/access.html` · Resources: `.../easley/resources.html` · Scheduler: `.../easley/scheduler.html` · Interactive: `.../easley/interactive.html` · Software: `.../easley/software.html` · GPUs: `.../easley/gpu.html` · Data transfer: `.../easley/datatransfer.html`
- Behar, E., et al. (2022). Menura: a numerical tool designed for solar wind interaction with small bodies. *Annales Geophysicae*, 40(1), 281–297. https://doi.org/10.5194/angeo-40-281-2022
- Menura v1 source: https://zenodo.org/records/6517018
