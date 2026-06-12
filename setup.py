# setup.py
import os
import shlex
import subprocess
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

# Read the long description from README
long_description = ""
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    with open(readme_path, "r", encoding="utf-8") as f:
        long_description = f.read()

class OptionalOpenMPBuildExt(build_ext):
    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception:
            if not getattr(ext, "_pyrtx_openmp_auto", False):
                raise
            ext.extra_compile_args = [arg for arg in ext.extra_compile_args if arg != "-fopenmp"]
            ext.extra_link_args = [arg for arg in ext.extra_link_args if arg != "-fopenmp"]
            super().build_extension(ext)


def _pkg_config(package, flag):
    try:
        out = subprocess.check_output(["pkg-config", flag, package], text=True).strip()
    except Exception:
        return []
    return shlex.split(out)


def _embree4_extension():
    include_dirs = []
    library_dirs = []
    libraries = []
    extra_compile_args = ["-O3"]
    extra_link_args = []

    root = os.environ.get("PYRTX_EMBREE4_ROOT")
    if root:
        root_path = Path(root)
        include_dirs.append(str(root_path / "include"))
        for libname in ("lib64", "lib"):
            libdir = root_path / libname
            if libdir.exists():
                library_dirs.append(str(libdir))

    include_env = os.environ.get("PYRTX_EMBREE4_INCLUDE_DIR")
    libdir_env = os.environ.get("PYRTX_EMBREE4_LIBRARY_DIR")
    libs_env = os.environ.get("PYRTX_EMBREE4_LIBRARIES")
    have_explicit_paths = bool(include_env and libdir_env)

    if include_env:
        include_dirs.extend(include_env.split(os.pathsep))
    if libdir_env:
        library_dirs.extend(libdir_env.split(os.pathsep))
    if libs_env:
        libraries.extend([lib for lib in libs_env.replace(",", os.pathsep).split(os.pathsep) if lib])

    if not have_explicit_paths:
        for flag in _pkg_config("embree4", "--cflags"):
            if flag.startswith("-I"):
                include_dirs.append(flag[2:])
            else:
                extra_compile_args.append(flag)
        for flag in _pkg_config("embree4", "--libs"):
            if flag.startswith("-L"):
                library_dirs.append(flag[2:])
            elif flag.startswith("-l"):
                libraries.append(flag[2:])
            else:
                extra_link_args.append(flag)

    for prefix in ("/usr", "/usr/local", "/opt/homebrew"):
        inc = Path(prefix) / "include"
        lib = Path(prefix) / "lib"
        lib64 = Path(prefix) / "lib64"
        if (inc / "embree4" / "rtcore.h").exists():
            include_dirs.append(str(inc))
        if lib.exists():
            library_dirs.append(str(lib))
        if lib64.exists():
            library_dirs.append(str(lib64))

    if not any((Path(inc) / "embree4" / "rtcore.h").exists() for inc in include_dirs):
        return []

    if not libraries:
        libraries.append("embree4")

    openmp = os.environ.get("PYRTX_EMBREE4_OPENMP", "auto").lower()
    if openmp not in {"auto", "on", "off"}:
        raise RuntimeError("PYRTX_EMBREE4_OPENMP must be auto, on, or off")
    if openmp in {"auto", "on"}:
        extra_compile_args.append("-fopenmp")
        extra_link_args.append("-fopenmp")

    ext = Extension(
        "pyRTX._embree4_backend",
        sources=["pyRTX/native/embree4_backend.c"],
        include_dirs=sorted(set(include_dirs)),
        library_dirs=sorted(set(library_dirs)),
        libraries=list(dict.fromkeys(libraries)),
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
    ext._pyrtx_openmp_auto = openmp == "auto"
    return [ext]


setup(
    name='pyRTX',
    version='1.0',
    author='Gael Cascioli',
    author_email='gael.cascioli@nasa.gov',
    description='Non grav. forces modelling for deep space probes using raytracing',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/gaelccc/pyRTX',
    packages=find_packages(exclude=['tests', 'docs', 'examples']),
    
    install_requires=[
        'numba',
        'numpy',
        'matplotlib',
        'pyglet==1.5.15',
        'rtree',
        'scipy',
        'shapely',
        'spiceypy',
        'tqdm',
        'trimesh==3.10.7',
        'wget',
        'pathos',
        'cython',
        'pytest',
        'xarray',
    ],
    
    # Package data - install_deps.py should be included
    package_data={
        'pyRTX': [
            'lib/*',
            'data/*',
        ],
    },
    
    # Classifiers
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Physics',
        'Topic :: Scientific/Engineering :: Astronomy',
        'License :: OSI Approved :: MIT License',  # Add your license
        'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS :: MacOS X',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
    ],
    
    # Python version requirement
    python_requires='>=3.8',
    
    # Include additional files
    include_package_data=True,
    zip_safe=False,
    ext_modules=_embree4_extension(),
    cmdclass={"build_ext": OptionalOpenMPBuildExt},
)
