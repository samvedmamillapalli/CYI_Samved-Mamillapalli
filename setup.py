from setuptools import setup, find_packages

setup(
    name="agri-research",
    version="0.1.0",
    description="AI-Driven Crop Yield Prediction & Agricultural Intelligence Platform",
    author="[Your Name]",
    python_requires=">=3.10,<3.12",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.24.0,<2.0.0",
        "pandas>=2.0.0,<2.1.0",
        "scikit-learn>=1.2.0,<1.4.0",
        "fastapi>=0.95.0,<0.100.0",
        "uvicorn[standard]>=0.22.0,<0.24.0",
        "sqlalchemy>=1.4.48,<2.1.0",
        "pgvector>=0.2.4,<0.3.0",
        "sentence-transformers>=2.2.2,<2.3.0",
        "faiss-cpu>=1.7.4,<1.8.0",
        "pydantic>=1.10.8,<2.0.0",
        "python-dotenv>=1.0.0,<1.1.0",
        "loguru>=0.7.0,<0.8.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.3.0,<8.0.0",
            "pytest-cov>=4.1.0,<5.0.0",
            "pytest-asyncio>=0.21.0,<0.22.0",
            "httpx>=0.24.0,<0.25.0",
        ],
        "gpu": ["faiss-gpu"],
    },
)
