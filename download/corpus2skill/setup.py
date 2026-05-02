"""Setup configuration for Corpus2Skill."""

from setuptools import setup, find_packages

setup(
    name="corpus2skill",
    version="1.0.0",
    description="Don't Retrieve, Navigate! Distill document corpora into navigable skill hierarchies.",
    author="Corpus2Skill",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scikit-learn>=1.3",
        "scipy>=1.11",
        "aiohttp>=3.9",
        "pyyaml>=6.0",
        "rich>=13.0",
        "click>=8.0",
    ],
    extras_require={
        "sentence": [
            "sentence-transformers>=2.2",
            "torch>=2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "corpus2skill=corpus2skill.__main__:main",
        ],
    },
)
