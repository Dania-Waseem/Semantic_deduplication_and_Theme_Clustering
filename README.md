# 🔍 Scalable Semantic Deduplication and Theme Clustering
### for Large-Scale Public Feedback using Parallel and Distributed NLP Techniques

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white&style=flat-square"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white&style=flat-square"/>
  <img src="https://img.shields.io/badge/NLP-SBERT%20%7C%20TF--IDF%20%7C%20KMeans-8B5CF6?style=flat-square"/>
  <img src="https://img.shields.io/badge/PDC-MPI%20%7C%20joblib%20%7C%20FAISS%20%7C%20GPU-10B981?style=flat-square"/>
  <img src="https://img.shields.io/badge/License-MIT-6B7280?style=flat-square"/>
</p>

---

## 📌 Overview

Public feedback portals and policy platforms receive thousands of citizen submissions daily — many of which are **exact duplicates**, **near-duplicates**, or **semantically equivalent** entries that distort analysis and inflate perceived issue frequency.

This project builds a **scalable NLP + parallel computing toolkit** that:

- Detects and removes semantic duplicates beyond keyword matching using dense sentence embeddings
- Clusters feedback into meaningful policy themes automatically
- Demonstrates significant runtime reduction through shared-memory parallelism, MPI distributed computing, and GPU acceleration
- Combines both tasks into a unified dual-task inference interface — one input, two simultaneous outputs

---

## 🏗️ System Architecture

```
                        Raw Text Input
                              │
          ┌───────────────────┴────────────────────┐
          │                                        │
   QQP (404K pairs)                    20 Newsgroups (18K docs)
   duplicate / non-duplicate           20 ground-truth categories
          │                                        │
    Preprocessing                          Preprocessing
    parallel chunk cleaning                parallel chunk cleaning
          │                                        │
          └───────────────┬────────────────────────┘
                          │
               Shared SBERT Encoder
          all-MiniLM-L6-v2 · 384-d · GPU batch
                    /              \
                   /                \
     Deduplication Engine      Theme Clustering Engine      
                   \                /
                    \              /
               Unified Demo Interface
        dedup check + theme label from one input
```

---

## 🗂️ Repository Structure

```
semantic-dedup-clustering/
│
├── 📁 data/
│   ├── raw/
│   │   ├── quora_questions.csv              ← QQP raw download
│   │   └── 20newsgroups.csv                 ← 20NG raw download
│   ├── processed/
│   │   ├── qqp_train.csv                    ← 80% train split
│   │   ├── qqp_test.csv                     ← 20% test split
│   │   └── ng_cleaned.csv                   ← cleaned 20NG docs
│   └── embeddings/
│       ├── qqp_q1_embeddings.npy            ⚠️  Large — see Google Drive
│       ├── qqp_q2_embeddings.npy            ⚠️  Large — see Google Drive
│       ├── qqp_test_q1_embeddings.npy       ⚠️  Large — see Google Drive
│       ├── qqp_test_q2_embeddings.npy       ⚠️  Large — see Google Drive
│       ├── ng_embeddings.npy                ⚠️  Large — see Google Drive
│       ├── tfidf_vectorizer.pkl
│       ├── tfidf_train_q1.npz
│       ├── tfidf_train_q2.npz
│       ├── tfidf_test_q1.npz
│       ├── tfidf_test_q2.npz
│       └── dedup_threshold.pkl
│
├── 📁 notebooks/
│   ├── A_01_preprocessing.ipynb             ← QQP load, clean, parallel benchmark
│   ├── A_02_sbert_embeddings.ipynb          ← TF-IDF + SBERT encoding, GPU vs CPU
│   ├── A_03_dedup_sequential.ipynb          ← O(n²) cosine sim, threshold tuning, F1
│   ├── A_04_dedup_parallel.ipynb            ← joblib block-wise, FAISS, MPI
│   ├── A_05_dedup_faiss.ipynb               ← FAISS IVFFlat ANN, nprobe sweep
│   ├── B_01_preprocessing.ipynb             ← 20NG load, clean, parallel benchmark
│   ├── B_02_sbert_embeddings.ipynb          ← 20NG encoding, GPU experiment
│   ├── B_03_clustering_sequential.ipynb     ← KMeans, DBSCAN, silhouette, ARI
│   ├── B_04_clustering_parallel.ipynb       ← joblib k-sweep, MiniBatchKMeans
│   ├── AB_06_benchmarking.ipynb             ← combined speedup plots, Amdahl analysis
│   └── AB_07_unified_demo.ipynb             ← dual-task inference from single input
│
├── 📁 src/
│   ├── preprocess.py                        ← clean_text, parallel_clean, load_qqp
│   ├── embeddings.py                        ← build_tfidf, load_sbert, encode, save/load
│   ├── dedup_sequential.py                  ← cosine sim, threshold sweep, F1
│   ├── dedup_parallel.py                    ← block-wise joblib, tracemalloc
│   ├── clustering.py                        ← KMeans, DBSCAN, silhouette, ARI, t-SNE
│   ├── clustering_parallel.py               ← MiniBatchKMeans, joblib k-sweep
│   ├── mpi_dedup.py                         ← MPI scatter/gather deduplication script
│   ├── benchmarks.py                        ← unified timing, speedup, Amdahl
│   └── demo.py                              ← unified inference: dedup + theme
│
├── 📁 results/
│   ├── figures/
│   │   ├── d_label_distribution.png
│   │   ├── d_question_length_dist.png
│   │   ├── d_preprocessing_speedup.png
│   │   ├── d_gpu_vs_cpu_speed.png
│   │   ├── d_batch_size_experiment.png
│   │   ├── d_tfidf_vs_sbert_sample.png
│   │   ├── d_threshold_f1_curve.png
│   │   ├── d_confusion_matrix.png
│   │   ├── d_speedup_efficiency_curve.png
│   │   ├── d_mpi_speedup.png
│   │   ├── d_faiss_recall_vs_speed.png
│   │   ├── c_silhouette_scores.png
│   │   ├── c_tsne_clusters.png
│   │   ├── c_speedup_cluster.png
│   │   └── all_strategies_comparison.png
│   ├── metrics/
│   │   ├── preprocessing_speed.csv
│   │   ├── d_embedding_speed.csv
│   │   ├── dedup_sequential_metrics.csv
│   │   ├── dedup_parallel_metrics.csv
│   │   ├── parallel_speedup.csv
│   │   ├── mpi_results_combined.csv
│   │   ├── faiss_benchmark.csv
│   │   ├── cluster_results.csv
│   │   └── all_strategies_summary.csv
│   └── models/
│       ├── faiss_index.bin                  ⚠️  Large — see Google Drive
│       └── kmeans_best.pkl
│
├── 📁 paper/
│   └── draft.pdf
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ☁️ Large Files — Google Drive

Embedding arrays (`.npy`) and the FAISS index (`.bin`) exceed GitHub's file size limit and are stored on Google Drive. Download them before running any notebook from A_03 onwards.

### 📂 [Access all large files here](https://drive.google.com/drive/folders/138ABovgkzsLno6ZkgYk0dNwnjyfmAgLp?usp=sharing)

| File | Approx Size | Description |
|------|------------|-------------|
| `qqp_q1_embeddings.npy` | ~620 MB | SBERT embeddings — all 404K question1 vectors (404K × 384) |
| `qqp_q2_embeddings.npy` | ~620 MB | SBERT embeddings — all 404K question2 vectors (404K × 384) |
| `qqp_test_q1_embeddings.npy` | ~124 MB | Test split — question1 embeddings |
| `qqp_test_q2_embeddings.npy` | ~124 MB | Test split — question2 embeddings |
| `ng_embeddings.npy` | ~28 MB | SBERT embeddings — all 18K 20NG documents (18K × 384) |
| `faiss_index.bin` | ~400 MB | FAISS IVFFlat index built on QQP q1 embeddings |

**After downloading**, place files as follows:

```bash
data/embeddings/qqp_q1_embeddings.npy
data/embeddings/qqp_q2_embeddings.npy
data/embeddings/qqp_test_q1_embeddings.npy
data/embeddings/qqp_test_q2_embeddings.npy
data/embeddings/ng_embeddings.npy
results/models/faiss_index.bin
```

---

## 📊 Datasets

### Quora Question Pairs (QQP)

| Property | Value |
|----------|-------|
| Total pairs | 404,290 |
| Label | `is_duplicate` (1 = duplicate, 0 = not) |
| Duplicate ratio | ~37% |
| Train split | 323,432 pairs (80%) |
| Test split | 80,858 pairs (20%) |
| Source | `load_dataset("quora")` via HuggingFace |
| Task | Semantic deduplication — Precision, Recall, F1 |

### 20 Newsgroups

| Property | Value |
|----------|-------|
| Total documents | 18,828 |
| Categories | 20 ground-truth topics |
| Examples | `sci.med`, `rec.sports`, `talk.politics.guns`, `comp.graphics` |
| Source | `sklearn.datasets.fetch_20newsgroups(subset='all', remove=('headers','footers','quotes'))` |
| Task | Theme clustering — Silhouette score, ARI, NMI |

> The `remove=('headers','footers','quotes')` flag is critical — without it, the model trivially identifies categories from the newsgroup header name rather than document content.

---

## 🧠 NLP Methods

| Method | Type | Used for |
|--------|------|----------|
| TF-IDF + Cosine Similarity | Sparse, count-based | Baseline deduplication |
| TF-IDF + KMeans | Sparse, count-based | Baseline clustering |
| Jaccard n-gram Similarity | Overlap-based | Classical near-duplicate baseline |
| **SBERT** `all-MiniLM-L6-v2` | Dense transformer · 384-d | Main deduplication + clustering |
| FAISS IVFFlat ANN | Approximate nearest neighbour | Scalable similarity search |
| KMeans (k=5..25 sweep) | Centroid clustering | Sequential clustering baseline |
| MiniBatchKMeans | Online, memory-efficient | Scalable parallel clustering |
| DBSCAN | Density-based clustering | Non-spherical cluster detection |
| t-SNE / UMAP | Dimensionality reduction | 2D cluster visualisation |

### Why SBERT over Word2Vec / GloVe?

Word2Vec and GloVe produce **word-level** vectors. To get a sentence representation you average word vectors — which loses word order and context completely. `"Dog bites man"` and `"Man bites dog"` get identical averaged Word2Vec vectors.

SBERT encodes the **full sentence** through 6 transformer layers with self-attention, preserving word order, context, and semantic meaning. It was fine-tuned on sentence-pair similarity tasks, making it directly optimal for deduplication.

---

## ⚡ PDC Methods

| Technique | Syllabus Module | Notebook |
|-----------|----------------|---------|
| Sequential baseline + hotspot identification (cProfile) | Sequential computing | `A_03`, `B_03` |
| `joblib.Parallel` block-wise cosine similarity | Shared memory parallelism | `A_04` |
| `concurrent.futures.ProcessPoolExecutor` | Shared memory parallelism | `A_04` |
| MPI Scatter / Gather (`mpi4py`) | Distributed memory / message passing | `mpi_dedup.py` |
| FAISS + `omp_set_num_threads` (OpenMP) | Shared memory threading | `A_05` |
| GPU batch SBERT encoding (Colab T4, CUDA) | GPU acceleration | `A_02`, `B_02` |
| Batch size sweep (parallelism tuning) | GPU parallel inference | `A_02` |
| `joblib.Parallel` k-value sweep | Parallel task decomposition | `B_04` |
| Amdahl's Law: S(n) = 1 / (1 − p + p/n) | Performance modelling | `AB_06` |
| `tracemalloc` peak memory profiling | Memory efficiency | all notebooks |

### PDC Experiments at a Glance

```
Experiment 1 — Sequential vs Parallel Deduplication
  N ∈ {1K, 5K, 10K, 20K, 50K}
  Metrics: Speedup S = T₁/Tₙ  ·  Efficiency E = S/n  ·  Peak RAM

Experiment 2 — MPI Distributed Deduplication
  Processes ∈ {1, 2, 4, 6, 8}  (--oversubscribe, Colab 2 cores)
  Pattern: Scatter embeddings → each rank computes → Gather results
  Metrics: Speedup  ·  Efficiency  ·  Amdahl parallelisable fraction p

Experiment 3 — FAISS ANN vs Exact Search
  IndexFlatIP (exact) vs IndexIVFFlat (nprobe sweep 1 → 64)
  Metrics: Query time  ·  Recall@k  ·  Index build time

Experiment 4 — GPU vs CPU SBERT Encoding
  Colab T4 GPU runtime vs CPU-only runtime
  Metrics: Throughput (sentences/sec)  ·  Speedup ratio

Experiment 5 — Parallel Clustering k-sweep
  Sequential: k=5,6,...,25 one at a time
  Parallel: joblib n_jobs=-1, all k values simultaneously
  Metrics: Total wall time  ·  Best k by Silhouette score
```

---

## 🚀 Quickstart

### 1 — Clone

```bash
git clone https://github.com/yourusername/semantic-dedup-clustering.git
cd semantic-dedup-clustering
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

For GPU FAISS (Colab GPU runtime only):

```bash
pip install faiss-gpu
```

### 3 — Download large files

Download from the [Google Drive folder](https://drive.google.com/drive/folders/138ABovgkzsLno6ZkgYk0dNwnjyfmAgLp?usp=sharing) and place in `data/embeddings/` and `results/models/`.

### 4 — Run notebooks in order

**Deduplication pipeline:**
```
A_01_preprocessing → A_02_sbert_embeddings → A_03_dedup_sequential
→ A_04_dedup_parallel → A_05_dedup_faiss
```

**Clustering pipeline:**
```
B_01_preprocessing → B_02_sbert_embeddings → B_03_clustering_sequential
→ B_04_clustering_parallel
```

**Combined (run after both pipelines complete):**
```
AB_06_benchmarking → AB_07_unified_demo
```

> All notebooks are designed for **Google Colab**.
> Switch to **T4 GPU** runtime for embedding and GPU experiments:
> `Runtime → Change runtime type → T4 GPU`

### 5 — Run MPI experiment

```bash
# Install mpi4py first
pip install mpi4py

# Run with increasing process counts
mpiexec --allow-run-as-root --oversubscribe -np 1 python src/mpi_dedup.py
mpiexec --allow-run-as-root --oversubscribe -np 2 python src/mpi_dedup.py
mpiexec --allow-run-as-root --oversubscribe -np 4 python src/mpi_dedup.py
mpiexec --allow-run-as-root --oversubscribe -np 6 python src/mpi_dedup.py
mpiexec --allow-run-as-root --oversubscribe -np 8 python src/mpi_dedup.py
```

> `--oversubscribe` is required on Colab (2 physical cores) to simulate more processes.
> Results saved automatically to `results/metrics/mpi_result_Xproc.csv`.

---

## 📦 requirements.txt

```
sentence-transformers>=2.2.2
scikit-learn>=1.3.0
faiss-cpu>=1.7.4
mpi4py>=3.1.4
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
joblib>=1.3.0
scipy>=1.11.0
torch>=2.0.0
datasets>=2.14.0
umap-learn>=0.5.3
tqdm>=4.65.0
```



## 🔬 Unified Demo

`AB_07_unified_demo.ipynb` and `src/demo.py` combine both systems:

```
Input: any text string
         │
    SBERT encodes once → 384-d vector
         │
    ┌────┴──────────────┐
    │                   │
Dedup check         Theme assign
FAISS search        Nearest centroid
vs QQP corpus       vs 20NG centroids
    │                   │
    └────────┬──────────┘
             │
     Combined output:
     ┌─────────────────────────────────────────────┐
     │ Duplicate : YES  (similarity = 0.91)        │
     │ Similar to: "Why is my WiFi so slow?"       │
     │ Theme     : comp.sys.ibm.pc.hardware        │
     └─────────────────────────────────────────────┘
```

SBERT is the bridge — both systems share the same 384-dimensional embedding space, so one encoding serves both tasks simultaneously.

---

## 📄 Paper

Research paper is in `paper/draft.pdf`.

**Sections:** Introduction · Related Work · Datasets · NLP Methodology · PDC Methodology · Experiments · Results · Discussion · Conclusion

---

## 👩‍💻 Contributors

| Contributor | Contribution |
|-------------|-------------|
| **Munaza Tariq** | Semantic deduplication pipeline — QQP preprocessing, SBERT encoding, sequential & parallel dedup, FAISS ANN, MPI distributed experiment, benchmarking |
| **Dania Waseem** | Theme clustering pipeline — 20NG preprocessing, SBERT encoding, KMeans, MiniBatchKMeans, DBSCAN, parallel k-sweep, t-SNE visualisation, unified demo |

---



<p align="center">
  Built with &nbsp;
  <a href="https://www.sbert.net/">SBERT</a> ·
  <a href="https://github.com/facebookresearch/faiss">FAISS</a> ·
  <a href="https://mpi4py.readthedocs.io/">mpi4py</a> ·
  <a href="https://joblib.readthedocs.io/">joblib</a> ·
  <a href="https://colab.research.google.com/">Google Colab</a>
</p>
