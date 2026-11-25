from setuptools import find_packages, setup

setup(
    name="common-logger",
    version="1.0.0",
    description="Common Logger - Unified logging for all packages",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "rich>=13.0.0",
    ],
)


