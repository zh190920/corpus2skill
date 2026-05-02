"""
Hierarchical K-Means clustering for Corpus2Skill.

Implements the iterative bottom-up clustering described in the paper:
1. Embed documents
2. K-Means partition into ceil(n/p) groups
3. Summarize each cluster -> re-embed summaries
4. Repeat until #clusters <= K
5. Merge small clusters into nearest centroid
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from .embedder import EmbeddingBackend

logger = logging.getLogger(__name__)


@dataclass
class ClusterNode:
    """A node in the cluster hierarchy.

    Attributes:
        node_id: Unique identifier for this cluster node.
        label: Human-readable label (assigned later by LLM).
        summary: Cluster summary text (assigned later by LLM).
        level: Level in the hierarchy (0=leaf, increasing upward).
        doc_ids: Document IDs at this node (only populated for leaf clusters).
        children: Child cluster nodes.
        embedding: Dense vector representation of this cluster.
        parent: Parent node reference.
    """

    node_id: str
    label: str = ""
    summary: str = ""
    level: int = 0
    doc_ids: List[str] = field(default_factory=list)
    children: List["ClusterNode"] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None
    parent: Optional["ClusterNode"] = None

    @property
    def num_documents(self) -> int:
        """Count total documents in this subtree."""
        if self.doc_ids:
            return len(self.doc_ids)
        return sum(c.num_documents for c in self.children)

    def all_doc_ids(self) -> List[str]:
        """Collect all document IDs in this subtree."""
        if self.doc_ids:
            return list(self.doc_ids)
        ids = []
        for c in self.children:
            ids.extend(c.all_doc_ids())
        return ids


class HierarchicalClusterer:
    """Iterative hierarchical K-Means clustering.

    Args:
        branching_ratio: Target children per cluster (p).
        max_top_clusters: Maximum top-level clusters (K).
        min_cluster_size: Minimum cluster size before merging.
        embed_backend: Embedding backend for re-embedding summaries.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        branching_ratio: int = 10,
        max_top_clusters: int = 8,
        min_cluster_size: int = 3,
        embed_backend: Optional[EmbeddingBackend] = None,
        random_state: int = 42,
    ):
        self.p = branching_ratio
        self.K = max_top_clusters
        self.min_size = min_cluster_size
        self.embed_backend = embed_backend
        self.random_state = random_state
        self._node_counter = 0

    def _next_node_id(self, prefix: str = "C") -> str:
        self._node_counter += 1
        return f"{prefix}{self._node_counter:03d}"

    def cluster(
        self,
        doc_ids: List[str],
        embeddings: np.ndarray,
        doc_contents: List[str],
    ) -> List[ClusterNode]:
        """Build a hierarchical cluster tree from documents.

        Args:
            doc_ids: Document identifiers.
            embeddings: Document embeddings (n_docs, dim), L2-normalized.
            doc_contents: Full document texts.

        Returns:
            List of top-level ClusterNode objects (the skill forest).
        """
        n = len(doc_ids)
        logger.info(f"Starting hierarchical clustering: {n} docs, p={self.p}, K={self.K}")

        # Step 1: Create leaf-level clusters from first K-Means partition
        root_nodes = self._iterative_cluster(doc_ids, embeddings, doc_contents)

        # Step 2: Merge small clusters
        if self.min_size > 1:
            root_nodes = self._merge_small_clusters(root_nodes)

        # Step 3: Assign levels bottom-up
        for node in root_nodes:
            self._assign_levels(node)

        logger.info(f"Clustering complete: {len(root_nodes)} top-level skills, "
                     f"total nodes: {self._node_counter}")
        return root_nodes

    def _iterative_cluster(
        self,
        doc_ids: List[str],
        embeddings: np.ndarray,
        doc_contents: List[str],
    ) -> List[ClusterNode]:
        """Iterative bottom-up clustering.

        Level 0: Individual documents -> K-Means -> leaf clusters
        Level 1+: Re-embed cluster summaries -> K-Means -> higher clusters
        Until #clusters <= K
        """
        n = len(doc_ids)

        # If few documents, just create one cluster
        if n <= self.p:
            node = ClusterNode(
                node_id=self._next_node_id("L0-"),
                level=0,
                doc_ids=list(doc_ids),
                embedding=embeddings.mean(axis=0),
            )
            node.embedding = node.embedding / (np.linalg.norm(node.embedding) + 1e-10)
            return [node]

        # --- Level 0: Partition documents into clusters ---
        n_clusters_l0 = max(1, min(n // self.min_size, int(np.ceil(n / self.p))))

        kmeans = KMeans(
            n_clusters=n_clusters_l0,
            random_state=self.random_state,
            n_init=10,
            max_iter=300,
        )
        labels = kmeans.fit_predict(embeddings)

        # Create leaf cluster nodes
        leaf_clusters: List[ClusterNode] = []
        for cluster_idx in range(n_clusters_l0):
            member_indices = np.where(labels == cluster_idx)[0]
            if len(member_indices) == 0:
                continue

            member_ids = [doc_ids[i] for i in member_indices]
            member_embeds = embeddings[member_indices]

            # Cluster embedding = mean of member embeddings (L2 normalized)
            centroid = member_embeds.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-10)

            node = ClusterNode(
                node_id=self._next_node_id("L0-"),
                level=0,
                doc_ids=member_ids,
                embedding=centroid,
            )
            leaf_clusters.append(node)

        logger.info(f"Level 0: {len(leaf_clusters)} leaf clusters from {n} docs")

        # If already few enough, return as top-level
        if len(leaf_clusters) <= self.K:
            return leaf_clusters

        # --- Higher levels: iterative embed-cluster-summarize ---
        current_nodes = leaf_clusters
        level = 1

        while len(current_nodes) > self.K:
            n_current = len(current_nodes)
            n_clusters = max(1, min(n_current, int(np.ceil(n_current / self.p))))

            # Embed current nodes (use their centroid embeddings for clustering)
            current_embeds = np.array([n.embedding for n in current_nodes])

            kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=self.random_state + level,
                n_init=10,
                max_iter=300,
            )
            labels = kmeans.fit_predict(current_embeds)

            # Create parent nodes
            parent_nodes: List[ClusterNode] = []
            for cluster_idx in range(n_clusters):
                member_indices = np.where(labels == cluster_idx)[0]
                if len(member_indices) == 0:
                    continue

                member_nodes = [current_nodes[i] for i in member_indices]
                member_embeds = current_embeds[member_indices]

                centroid = member_embeds.mean(axis=0)
                centroid = centroid / (np.linalg.norm(centroid) + 1e-10)

                parent = ClusterNode(
                    node_id=self._next_node_id(f"L{level}-"),
                    level=level,
                    embedding=centroid,
                    children=member_nodes,
                )
                for child in member_nodes:
                    child.parent = parent

                parent_nodes.append(parent)

            logger.info(f"Level {level}: {len(parent_nodes)} clusters from {n_current} nodes")
            current_nodes = parent_nodes
            level += 1

        return current_nodes

    def _merge_small_clusters(self, nodes: List[ClusterNode]) -> List[ClusterNode]:
        """Merge clusters below minimum size into nearest neighbor."""
        if not nodes:
            return nodes

        merged = True
        while merged:
            merged = False
            # Find smallest cluster
            sizes = [(i, n.num_documents) for i, n in enumerate(nodes)]
            sizes.sort(key=lambda x: x[1])

            for idx, size in sizes:
                if size >= self.min_size:
                    break
                if len(nodes) <= 1:
                    break

                # Find nearest cluster by embedding similarity
                node = nodes[idx]
                best_sim = -1.0
                best_j = -1
                for j, other in enumerate(nodes):
                    if j == idx:
                        continue
                    sim = float(np.dot(node.embedding, other.embedding))
                    if sim > best_sim:
                        best_sim = sim
                        best_j = j

                if best_j >= 0:
                    # Merge node into nearest
                    target = nodes[best_j]
                    # Merge children or doc_ids
                    if node.children:
                        target.children.extend(node.children)
                        for c in node.children:
                            c.parent = target
                    if node.doc_ids:
                        target.doc_ids.extend(node.doc_ids)

                    # Update centroid
                    target.embedding = (target.embedding + node.embedding) / 2
                    target.embedding = target.embedding / (np.linalg.norm(target.embedding) + 1e-10)

                    # Remove merged node
                    nodes.pop(idx)
                    merged = True
                    break

        return nodes

    def _assign_levels(self, node: ClusterNode, level: int = 0):
        """Assign levels bottom-up. Leaves are level 1, root is the highest."""
        if not node.children:
            node.level = 1
            return

        max_child_level = 0
        for child in node.children:
            self._assign_levels(child, level + 1)
            max_child_level = max(max_child_level, child.level)

        node.level = max_child_level + 1
