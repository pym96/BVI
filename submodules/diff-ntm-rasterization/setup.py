from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
glm_path = os.path.join(base_dir, "third_party/glm/")

setup(
    name="diff_ntm_rasterization",
    packages=['diff_ntm_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_ntm_rasterization._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "cuda_rasterizer/utils.cu",
                "cuda_rasterizer/adam.cu",
                "cuda_rasterizer/query_grid.cu",
                "cuda_rasterizer/spherical_harmonics.cu",
                "rasterize_points.cu",
                "ext.cpp"
            ],
            include_dirs=[glm_path],
            define_macros=[("BVI_NATIVE_VARIANT", str(("affine", "perspective", "affine-guarded").index(os.environ.get("BVI_NATIVE_VARIANT", "affine"))))],
            extra_compile_args={
                "nvcc": ["--use_fast_math"]
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
