"""
Utility functions for user embedding and inference
"""

import torch
import numpy as np
from transformers import AutoTokenizer, BertModel
from typing import List, Union
import logging

logger = logging.getLogger(__name__)


class UserEmbeddingGenerator:
    """Generate embeddings for user action sequences"""
    
    def __init__(self, model_path="bert-base-uncased", device="auto"):
        """
        Initialize embedding generator
        
        Args:
            model_path: Path to fine-tuned model or HuggingFace model name
            device: Device to use (auto/cuda/cpu)
        """
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Loading model from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = BertModel.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Model loaded on device: {self.device}")
    
    def embed_actions(
        self,
        actions: Union[str, List[str]],
        pooling_strategy: str = "mean"
    ) -> np.ndarray:
        """
        Generate embedding for user actions
        
        Args:
            actions: Single action sequence string or list of action strings
            pooling_strategy: "mean", "cls", or "last"
        
        Returns:
            Embedding numpy array of shape (768,)
        """
        
        if isinstance(actions, list):
            text = " ".join(actions)
        else:
            text = actions
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate embedding
        with torch.no_grad():
            outputs = self.model(**inputs)
            last_hidden_state = outputs.last_hidden_state
        
        # Apply pooling strategy
        if pooling_strategy == "mean":
            # Mean pooling over all tokens
            embedding = last_hidden_state.mean(dim=1).cpu().numpy()[0]
        elif pooling_strategy == "cls":
            # Use [CLS] token
            embedding = last_hidden_state[:, 0, :].cpu().numpy()[0]
        elif pooling_strategy == "last":
            # Use last non-padded token
            attention_mask = inputs['attention_mask']
            last_token_indices = attention_mask.sum(dim=1) - 1
            embedding = last_hidden_state[0, last_token_indices[0], :].cpu().numpy()
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling_strategy}")
        
        return embedding
    
    def embed_batch(
        self,
        action_sequences: List[Union[str, List[str]]],
        pooling_strategy: str = "mean",
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Generate embeddings for multiple user action sequences
        
        Args:
            action_sequences: List of action sequences
            pooling_strategy: Pooling strategy to use
            batch_size: Batch size for processing
        
        Returns:
            Embeddings array of shape (n_sequences, 768)
        """
        embeddings = []
        
        for i in range(0, len(action_sequences), batch_size):
            batch = action_sequences[i:i+batch_size]
            
            for actions in batch:
                embedding = self.embed_actions(actions, pooling_strategy)
                embeddings.append(embedding)
            
            if (i + batch_size) % (batch_size * 5) == 0:
                logger.info(f"Processed {min(i + batch_size, len(action_sequences))}/{len(action_sequences)} sequences")
        
        return np.array(embeddings)


class SimilarityCalculator:
    """Calculate similarity between user embeddings"""
    
    @staticmethod
    def cosine_similarity(embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity matrix
        
        Args:
            embeddings: Array of shape (n_users, embedding_dim)
        
        Returns:
            Similarity matrix of shape (n_users, n_users)
        """
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(embeddings)
    
    @staticmethod
    def euclidean_distance(embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate euclidean distance matrix
        
        Args:
            embeddings: Array of shape (n_users, embedding_dim)
        
        Returns:
            Distance matrix of shape (n_users, n_users)
        """
        from sklearn.metrics.pairwise import euclidean_distances
        return euclidean_distances(embeddings)
    
    @staticmethod
    def find_similar_users(
        target_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        top_k: int = 5,
        metric: str = "cosine"
    ) -> List[tuple]:
        """
        Find most similar users to target
        
        Args:
            target_embedding: Target user embedding
            candidate_embeddings: Pool of candidate embeddings
            top_k: Number of similar users to return
            metric: "cosine" or "euclidean"
        
        Returns:
            List of (index, score) tuples sorted by similarity
        """
        if metric == "cosine":
            similarities = cosine_similarity(
                target_embedding.reshape(1, -1),
                candidate_embeddings
            )[0]
            top_indices = np.argsort(similarities)[::-1][:top_k]
            return [(idx, similarities[idx]) for idx in top_indices]
        
        elif metric == "euclidean":
            distances = euclidean_distance(
                target_embedding.reshape(1, -1),
                candidate_embeddings
            )[0]
            top_indices = np.argsort(distances)[:top_k]
            return [(idx, distances[idx]) for idx in top_indices]
        
        else:
            raise ValueError(f"Unknown metric: {metric}")


class UserClusterer:
    """Clustering utilities for user embeddings"""
    
    @staticmethod
    def kmeans_clustering(embeddings: np.ndarray, n_clusters: int = 4) -> np.ndarray:
        """
        Cluster users using K-means
        
        Args:
            embeddings: Array of shape (n_users, embedding_dim)
            n_clusters: Number of clusters
        
        Returns:
            Cluster assignments of shape (n_users,)
        """
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import KMeans
        
        # Normalize embeddings
        scaler = StandardScaler()
        embeddings_norm = scaler.fit_transform(embeddings)
        
        # Cluster
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(embeddings_norm)
        
        return clusters
    
    @staticmethod
    def silhouette_score(embeddings: np.ndarray, clusters: np.ndarray) -> float:
        """
        Calculate silhouette score for clustering quality
        
        Args:
            embeddings: User embeddings
            clusters: Cluster assignments
        
        Returns:
            Silhouette score (-1 to 1, higher is better)
        """
        from sklearn.metrics import silhouette_score
        return silhouette_score(embeddings, clusters)
    
    @staticmethod
    def davies_bouldin_score(embeddings: np.ndarray, clusters: np.ndarray) -> float:
        """
        Calculate Davies-Bouldin score for clustering quality
        
        Args:
            embeddings: User embeddings
            clusters: Cluster assignments
        
        Returns:
            Davies-Bouldin score (lower is better)
        """
        from sklearn.metrics import davies_bouldin_score
        return davies_bouldin_score(embeddings, clusters)


class EmbeddingVisualizer:
    """Visualization utilities for embeddings"""
    
    @staticmethod
    def reduce_to_2d(embeddings: np.ndarray, method: str = "pca") -> np.ndarray:
        """
        Reduce embeddings to 2D for visualization
        
        Args:
            embeddings: Array of shape (n_users, embedding_dim)
            method: "pca" or "tsne"
        
        Returns:
            2D embeddings of shape (n_users, 2)
        """
        if method == "pca":
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            return pca.fit_transform(embeddings)
        
        elif method == "tsne":
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2, random_state=42)
            return tsne.fit_transform(embeddings)
        
        else:
            raise ValueError(f"Unknown method: {method}")
    
    @staticmethod
    def plot_embeddings(
        embeddings_2d: np.ndarray,
        labels: np.ndarray = None,
        title: str = "User Embeddings",
        figsize: tuple = (10, 8)
    ):
        """
        Plot 2D embeddings
        
        Args:
            embeddings_2d: 2D embeddings
            labels: Optional labels/clusters for coloring
            title: Plot title
            figsize: Figure size
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if labels is not None:
            scatter = ax.scatter(
                embeddings_2d[:, 0],
                embeddings_2d[:, 1],
                c=labels,
                cmap="viridis",
                s=100,
                alpha=0.6,
                edgecolors="black",
                linewidth=0.5
            )
            plt.colorbar(scatter, ax=ax, label="Cluster/Label")
        else:
            ax.scatter(
                embeddings_2d[:, 0],
                embeddings_2d[:, 1],
                s=100,
                alpha=0.6,
                edgecolors="black",
                linewidth=0.5
            )
        
        ax.set_xlabel("First Principal Component")
        ax.set_ylabel("Second Principal Component")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)
        
        return fig, ax
