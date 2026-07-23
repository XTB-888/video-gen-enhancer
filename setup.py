from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ltx-avatar-enhancer",
    version="0.1.0",
    author="LTX Avatar Enhancer Team",
    author_email="",
    description="Enhanced LTX 2.3 framework for high-fidelity audio-driven digital human generation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ltx-avatar-enhancer",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest>=7.0", "black>=23.0", "flake8>=6.0", "mypy>=1.0"],
        "comfyui": ["comfyui-frontend-package>=1.0.0"],
    },
)
