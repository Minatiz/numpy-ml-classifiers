"""Setup configuration for the seal classifier package."""

from setuptools import setup, find_packages

setup(
    name="seal-classifier",
    version="1.0.0",
    description="Binary classification of seal images using from-scratch MLP and Logistic Discrimination classifiers",
    author="Alex Minati",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
    ],
    entry_points={
        "console_scripts": [
            "logistic-classifier=src.logistic_classifier:main",
            "mlp-classifier=src.mlp_classifier:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
