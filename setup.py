from setuptools import setup, find_packages

setup(
    name="agri-research",
    version="0.1.0",
    description="AI-Driven Crop Yield Prediction & Agricultural Intelligence Platform",
    author="[Your Name]",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "fastapi",
        "uvicorn",
        "sqlalchemy",
        "sentence-transformers",
        "faiss-cpu",
        "pydantic",
        "python-dotenv",
        "loguru",
    ],
    extras_require={
        "dev": ["pytest", "pytest-cov", "pytest-asyncio", "httpx"],
        "gpu": ["faiss-gpu"],
    },
)
