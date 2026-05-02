"""
Corpus2Skill 嵌入后端。

支持两种后端：
1. "tfidf" - TF-IDF + TruncatedSVD（本地，无需 GPU，快速）
2. "sentence" - sentence-transformers（需要 torch + GPU 以获得最佳性能）

中文支持：TF-IDF 后端默认不使用英文停用词，以正确处理中文文本。
建议对中文文档使用 "sentence" 后端配合支持中文的模型（如 shibing624/text2vec-base-chinese）。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .loader import Document

logger = logging.getLogger(__name__)


class EmbeddingBackend(ABC):
    """嵌入后端抽象基类。"""

    @abstractmethod
    async def embed(self, texts: List[str]) -> np.ndarray:
        """将文本列表嵌入为稠密向量。

        Args:
            texts: 文本字符串列表。

        Returns:
            形状为 (len(texts), dim) 的 numpy 数组，行经过 L2 归一化。
        """
        ...

    @abstractmethod
    def dim(self) -> int:
        """返回嵌入维度。"""
        ...


class TfidfEmbeddingBackend(EmbeddingBackend):
    """TF-IDF + TruncatedSVD 嵌入后端。

    使用 scikit-learn 的 TfidfVectorizer 构建稀疏 TF-IDF 矩阵，
    然后使用 TruncatedSVD 投影到稠密低维空间。
    完全本地，无需 GPU。

    中文适配：
    - 默认不使用停用词列表（中文分词由 char n-gram 隐式处理）
    - 使用字符级 n-gram (analyzer='char') 来处理中文文本
    - 对中英文混合文本也能较好工作
    """

    def __init__(self, dim: int = 256, max_features: int = 50000, language: str = "chinese"):
        self._dim = dim
        self._max_features = max_features
        self._language = language

        # 中文使用字符级 n-gram，英文使用词级
        if language == "chinese":
            # 字符级分析器对中文更友好，无需分词器
            self._vectorizer = TfidfVectorizer(
                max_features=max_features,
                analyzer='char',
                ngram_range=(1, 4),  # 字符 1-4 gram 覆盖中文字和常见词组
                sublinear_tf=True,
                max_df=0.95,
                min_df=2,
                lowercase=True,
            )
        else:
            # 英文使用词级分析
            self._vectorizer = TfidfVectorizer(
                max_features=max_features,
                stop_words="english",
                sublinear_tf=True,
                max_df=0.95,
                min_df=2,
            )
        self._svd = TruncatedSVD(n_components=dim, random_state=42)
        self._fitted = False

    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: List[str]) -> np.ndarray:
        """使用 TF-IDF + SVD 嵌入文本。

        首次调用时拟合 vectorizer 和 SVD，后续调用仅转换。
        """
        if not texts:
            return np.array([]).reshape(0, self._dim)

        logger.info(f"TF-IDF 嵌入 {len(texts)} 个文本 (dim={self._dim}, 语言={self._language})")

        # 拟合或转换
        tfidf_matrix = self._vectorizer.fit_transform(texts)

        if not self._fitted:
            # 如果特征数少于请求的维度，调整 SVD 维度
            actual_dim = min(self._dim, tfidf_matrix.shape[1] - 1)
            if actual_dim < self._dim:
                logger.info(f"将 SVD 维度从 {self._dim} 降低到 {actual_dim}")
                self._svd = TruncatedSVD(n_components=actual_dim, random_state=42)
                self._dim = actual_dim

            dense = self._svd.fit_transform(tfidf_matrix)
            self._fitted = True
        else:
            dense = self._svd.transform(tfidf_matrix)

        # L2 归一化
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        dense = dense / norms

        logger.info(f"嵌入结果形状: {dense.shape}")
        return dense


class SentenceEmbeddingBackend(EmbeddingBackend):
    """Sentence-transformers 嵌入后端。

    需要安装 torch 和 sentence-transformers。
    中文推荐模型：shibing624/text2vec-base-chinese
    """

    def __init__(self, model_name: str = "shibing624/text2vec-base-chinese"):
        self._model_name = model_name
        self._model = None

    def dim(self) -> int:
        if self._model is None:
            self._load_model()
        return self._model.get_sentence_embedding_dimension()

    def _load_model(self):
        from sentence_transformers import SentenceTransformer

        logger.info(f"正在加载 sentence-transformer 模型: {self._model_name}")
        self._model = SentenceTransformer(self._model_name)

    async def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([]).reshape(0, self.dim())

        if self._model is None:
            self._load_model()

        logger.info(f"使用 {self._model_name} 嵌入 {len(texts)} 个文本")
        embeddings = self._model.encode(texts, show_progress_bar=False, batch_size=64)
        result = np.array(embeddings)

        # L2 归一化
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        result = result / norms

        return result


def create_embed_backend(backend: str = "tfidf", **kwargs) -> EmbeddingBackend:
    """创建嵌入后端的工厂函数。

    Args:
        backend: "tfidf" 或 "sentence"。
        **kwargs: 后端特定参数。

    Returns:
        EmbeddingBackend 实例。
    """
    if backend == "tfidf":
        return TfidfEmbeddingBackend(
            dim=kwargs.get("embed_dim", 256),
            language=kwargs.get("language", "chinese"),
        )
    elif backend == "sentence":
        return SentenceEmbeddingBackend(
            model_name=kwargs.get("embed_model", "shibing624/text2vec-base-chinese")
        )
    else:
        raise ValueError(f"未知嵌入后端: {backend}。请使用 'tfidf' 或 'sentence'。")
