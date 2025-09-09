import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
import numpy as np
import time
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingGemmaModel:
    def __init__(self):
        self.model_name = "google/gemma-2b"  # Using Gemma as base for embedding
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Embedding Gemma on device: {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
        except Exception as e:
            logger.error(f"Error loading Gemma model: {e}")
            # Fallback to a smaller model if Gemma is not available
            logger.info("Falling back to DistilBERT for Gemma comparison")
            self.model_name = "distilbert-base-uncased"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use mean pooling of last hidden states
                last_hidden_states = outputs.last_hidden_state
                attention_mask = inputs['attention_mask']
                
                # Mean pooling
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
                batch_embeddings = torch.sum(last_hidden_states * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                
            embeddings.append(batch_embeddings.cpu().numpy())
        
        return np.vstack(embeddings)

class NomicEmbedModel:
    def __init__(self):
        self.model_name = "nomic-ai/nomic-embed-text-v1.5"
        logger.info("Loading Nomic Embed Text model")
        
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            logger.error(f"Error loading Nomic model: {e}")
            # Fallback to all-MiniLM-L6-v2 if Nomic is not available
            logger.info("Falling back to all-MiniLM-L6-v2 for Nomic comparison")
            self.model_name = "all-MiniLM-L6-v2"
            self.model = SentenceTransformer(self.model_name)

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, show_progress_bar=True)

class EmbeddingEvaluator:
    def __init__(self):
        self.gemma_model = EmbeddingGemmaModel()
        self.nomic_model = NomicEmbedModel()

    def pad_embeddings(self, embeddings_1: np.ndarray, embeddings_2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pad embeddings with zeros to match dimensions"""
        dim_1 = embeddings_1.shape[1]
        dim_2 = embeddings_2.shape[1]

        target_dim = max(dim_1, dim_2)  # Use the larger dimension as target

        logger.info(f"Padding embeddings to target dimension: {target_dim}")

        if dim_1 < target_dim:
            # Pad embeddings_1 with zeros
            padding = np.zeros((embeddings_1.shape[0], target_dim - dim_1))
            embeddings_1 = np.hstack([embeddings_1, padding])
            logger.info(f"Padded first embeddings from {dim_1} to {target_dim}")

        if dim_2 < target_dim:
            # Pad embeddings_2 with zeros
            padding = np.zeros((embeddings_2.shape[0], target_dim - dim_2))
            embeddings_2 = np.hstack([embeddings_2, padding])
            logger.info(f"Padded second embeddings from {dim_2} to {target_dim}")

        return embeddings_1, embeddings_2
    
    def compute_similarity_metrics(self, embeddings: np.ndarray) -> dict:
        """Compute various similarity metrics for embeddings"""
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Cosine similarity matrix
        cos_sim_matrix = cosine_similarity(embeddings)
        
        # Remove diagonal (self-similarity)
        mask = np.ones(cos_sim_matrix.shape, dtype=bool)
        np.fill_diagonal(mask, False)
        similarities = cos_sim_matrix[mask]
        
        return {
            'mean_similarity': float(np.mean(similarities)),
            'std_similarity': float(np.std(similarities)),
            'min_similarity': float(np.min(similarities)),
            'max_similarity': float(np.max(similarities)),
            'similarity_distribution': similarities.tolist()[:100]  # Sample for visualization
        }
    
    def compute_clustering_metrics(self, embeddings: np.ndarray) -> dict:
        """Compute clustering quality metrics"""
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        
        # Try different numbers of clusters
        cluster_results = {}
        n_samples = len(embeddings)
        max_clusters = min(10, n_samples // 2)
        
        for n_clusters in range(2, max_clusters + 1):
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            # Silhouette score
            sil_score = silhouette_score(embeddings, cluster_labels)
            
            cluster_results[n_clusters] = {
                'silhouette_score': float(sil_score),
                'inertia': float(kmeans.inertia_)
            }
        
        return cluster_results
    
    def compare_models(self, texts: List[str]) -> dict:
        """Compare both embedding models on the given texts"""
        results = {
            'gemma': {},
            'nomic': {},
            'comparison': {}
        }
        
        # Generate embeddings with timing
        logger.info("Generating Gemma embeddings...")
        start_time = time.time()
        gemma_embeddings = self.gemma_model.encode(texts)
        logger.info(f"Gemma embeddings shape: {gemma_embeddings.shape}")
        gemma_time = time.time() - start_time
        
        logger.info("Generating Nomic embeddings...")
        start_time = time.time()
        nomic_embeddings = self.nomic_model.encode(texts)
        logger.info(f"Nomic embeddings shape: {nomic_embeddings.shape}")
        nomic_time = time.time() - start_time
        
        # Compute metrics for each model
        logger.info("Computing Gemma metrics...")
        results['gemma'] = {
            'model_name': self.gemma_model.model_name,
            'embedding_dim': gemma_embeddings.shape[1],
            'encoding_time': gemma_time,
            'similarity_metrics': self.compute_similarity_metrics(gemma_embeddings),
            'clustering_metrics': self.compute_clustering_metrics(gemma_embeddings)
        }
        
        logger.info("Computing Nomic metrics...")
        results['nomic'] = {
            'model_name': self.nomic_model.model_name,
            'embedding_dim': nomic_embeddings.shape[1],
            'encoding_time': nomic_time,
            'similarity_metrics': self.compute_similarity_metrics(nomic_embeddings),
            'clustering_metrics': self.compute_clustering_metrics(nomic_embeddings)
        }
        
        # Cross-model comparison
        from sklearn.metrics.pairwise import cosine_similarity
        if gemma_embeddings.shape[1] != nomic_embeddings.shape[1]:
            logger.info(f"Padding embeddings to match dimensions: Gemma {gemma_embeddings.shape[1]} vs Nomic {nomic_embeddings.shape[1]}")
            gemma_embeddings, nomic_embeddings = self.pad_embeddings(gemma_embeddings, nomic_embeddings)

        logger.info("Computing cross similarity between models...")
        cross_similarity = cosine_similarity(gemma_embeddings, nomic_embeddings)
        logger.info(f"Cross similarity matrix shape: {cross_similarity.shape}")
        
        results['comparison'] = {
            'cross_model_similarity': {
                'mean': float(np.mean(np.diag(cross_similarity))),
                'std': float(np.std(np.diag(cross_similarity))),
                'min': float(np.min(np.diag(cross_similarity))),
                'max': float(np.max(np.diag(cross_similarity)))
            },
            'speed_comparison': {
                'gemma_time': gemma_time,
                'nomic_time': nomic_time,
                'speed_ratio': gemma_time / nomic_time if nomic_time > 0 else float('inf')
            }
        }
        
        return results