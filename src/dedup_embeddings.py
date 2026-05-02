import numpy as np
import pickle
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
import torch


def load_embeddings(path='data/embeddings/qqp_embeddings.npy'):
    return np.load(path)


def load_tfidf(q1_path='data/embeddings/qqp_tfidf_matrix_q1.npz',
               q2_path='data/embeddings/qqp_tfidf_matrix_q2.npz',
               vec_path='data/embeddings/tfidf_vectorizer.pkl'):
    q1 = sp.load_npz(q1_path)
    q2 = sp.load_npz(q2_path)
    with open(vec_path, 'rb') as f:
        vectorizer = pickle.load(f)
    return q1, q2, vectorizer


def encode_new(texts, model_name='all-MiniLM-L6-v2', batch_size=64):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer(model_name, device=device)
    return model.encode(texts, batch_size=batch_size,
                        convert_to_numpy=True,
                        normalize_embeddings=True)


def tfidf_cosine_sims(q1_matrix, q2_matrix):
    q1_norm = normalize(q1_matrix)
    q2_norm = normalize(q2_matrix)
    return np.array(q1_norm.multiply(q2_norm).sum(axis=1)).flatten()


def sbert_cosine_sims(emb_q1, emb_q2):
    # Assumes embeddings are already L2-normalised
    return np.einsum('ij,ij->i', emb_q1, emb_q2)
