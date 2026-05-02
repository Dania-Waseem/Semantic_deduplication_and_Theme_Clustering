# 🔍 Scalable Semantic Deduplication and Theme Clustering
### for Large-Scale Public Feedback using Parallel and Distributed NLP Techniques

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white&style=flat-square"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white&style=flat-square"/>
  <img src="https://img.shields.io/badge/NLP-SBERT%20%7C%20TF--IDF%20%7C%20KMeans-8B5CF6?style=flat-square"/>
  <img src="https://img.shields.io/badge/PDC-MPI%20%7C%20joblib%20%7C%20FAISS%20%7C%20GPU-10B981?style=flat-square"/>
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
                     SBERT Encoder
                    /             \
                   /               \
     Deduplication Engine     Theme Clustering Engine      
                   \               /
                    \             /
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
│   │   ├── qqp_cleaned.csv                   
│   │   └── ng_cleaned.csv                   
│   └── embeddings/
│       ├── qqp_emb_q1.npy                   ⚠️  Large — see Google Drive
│       ├── qqp_emb_q2.npy                   ⚠️  Large — see Google Drive
│       ├── ng_embeddings.npy                ⚠️  Large — see Google Drive
│       ├── qqp_embeddings.npy               ⚠️  Large — see Google Drive
│       ├── qqp_tfidf_matrix_q1.npz
│       ├── qqp_tfidf_matrix_q2.npz
│       ├── best_cluster_labels.npy
│       ├── parallel_cluster_labels.npy
│       ├── all_sentences.pkl
│       ├── test_idx.npy
│       ├── tfidf_vectorizer.pkl
│   │   └── train_idx.npy
│
├── 📁 notebooks/
│   ├── C_01_preprocessing.ipynb
│   ├── C_02_sbert_embeddings.ipynb
│   ├── C_03_clustering_sequential.ipynb
│   ├── C_04_clustering_parallel.ipynb
│   ├── C_05_benchmarking.ipynb
│   ├── dedup_preprocessing.ipynb
│   ├── dedup_embeddings.ipynb
│   ├── dedup_serial.ipynb
│   ├── dedup_parallel.ipynb
│   ├── dedup_finetune.ipynb
│   └── dedup_faiss.ipynb
│

├── 📁 results/
│   ├── figures/
│   │   ├── ALL produced figures in notebooks saved here
│   ├── metrics/
│   │   ├── All produced metrics in notebooks saved here
│   └── models/
│       ├── faiss_index.bin                  ⚠️  Large — see Google Drive
│       └── dedup_threshold.pkl
│
├── 📁 paper/
│   └── draft.pdf
└── README.md
```

---

## ☁️ Large Files — Google Drive

### 📂 [Access all large files here](https://drive.google.com/drive/folders/138ABovgkzsLno6ZkgYk0dNwnjyfmAgLp?usp=sharing)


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

`demo.ipynb` combine both systems:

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

---

## 👩‍💻 Contributors

| Contributor | 
|-------------|
| **Munaza Tariq** | 
| **Dania Waseem** | 

---
## 📚 References

### 1. Quora Question Pairs (QQP) Dataset
Iyer, S., et al.  
*Quora Question Pairs Dataset*  
Available: https://huggingface.co/datasets/quora  


### 2. 20 Newsgroups Dataset
Lang, K. (1995)  
*Newsweeder: Learning to filter netnews*  
Scikit-learn Dataset:  
https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset  


### 3. Sentence-BERT (SBERT)
Reimers, N., & Gurevych, I. (2019)  
*Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*  
EMNLP-IJCNLP 2019  
https://arxiv.org/abs/1908.10084  

---
<p align="center">
  Built with &nbsp;
  <a href="https://www.sbert.net/">SBERT</a> ·
  <a href="https://github.com/facebookresearch/faiss">FAISS</a> ·
  <a href="https://mpi4py.readthedocs.io/">mpi4py</a> ·
  <a href="https://joblib.readthedocs.io/">joblib</a> ·
  <a href="https://colab.research.google.com/">Google Colab</a>
</p>
