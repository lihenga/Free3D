
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from setuptools import find_namespace_packages, setup

if __name__ == "__main__":
    setup(
        name="free3d-reproduction",
        version="0.1.0",
        description="Paper-based reconstruction of Free3D, retaining the Easy3D baseline",
        packages=find_namespace_packages(include=["easy3d*", "free3d*"]),
        python_requires=">=3.10",
        install_requires=["torch>=2.2", "numpy>=1.24", "PyYAML>=6", "Pillow>=9", "scipy>=1.10", "plyfile>=1.0"],
    )
