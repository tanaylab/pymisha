import glob
import os
from concurrent.futures import ThreadPoolExecutor

import numpy
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

src_files = sorted(glob.glob('src/*.cpp'))

compile_args = [
    '-std=c++17',
    '-Wno-unused-function',
    '-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION',
    '-DPYTHON',
    # No fused multiply-add: a build for a CPU that has it (as on the Ubuntu 26.04 CI
    # runners) rounds the 2D tracks' statistics differently, and the files then differ
    # from the bytes R misha writes
    '-ffp-contract=off',
]
link_args = []

if os.environ.get('PYMISHA_COVERAGE'):
    # atomic counters: BamReader inflates on threads, and racing counters go negative in lcov
    compile_args += ['-O0', '--coverage', '-fprofile-arcs', '-ftest-coverage', '-fprofile-update=atomic']
    link_args += ['--coverage']
elif os.environ.get('PYMISHA_UBSAN'):
    # PYMISHA_UBSAN=1 pip install -e . --no-build-isolation
    # UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=0 python -m pytest tests/... -n0
    #
    # UBSan's runtime links into a shared object cleanly, so pytest just works -
    # unlike ASan, whose runtime must be first in link order and therefore needs
    # LD_PRELOAD against a CPython that was not built with it.
    #
    # -UNDEBUG matters as much as the sanitizer: the default build passes
    # -DNDEBUG, so every assert() in the shared core - including the size checks
    # in QuadTreeReader.h - is a no-op in CI, in the wheels and in conda.
    compile_args += ['-O1', '-g', '-UNDEBUG', '-fno-omit-frame-pointer',
                     '-fsanitize=undefined', '-fsanitize=float-divide-by-zero']
    link_args += ['-fsanitize=undefined']
elif os.environ.get('PYMISHA_ASSERTS'):
    # PYMISHA_ASSERTS=1 pip install -e . --no-build-isolation
    #
    # The half of the sanitizer story that needs no sanitizer runtime, so it runs
    # anywhere: turn the asserts back on. The normal build passes -DNDEBUG, which
    # makes every assert() in the shared core a no-op - including the size checks
    # in QuadTreeReader.h - in CI, in the wheels and in conda alike.
    # _GLIBCXX_ASSERTIONS adds libstdc++'s own bounds checks on vector/string.
    compile_args += ['-O1', '-g', '-UNDEBUG', '-D_GLIBCXX_ASSERTIONS']
else:
    compile_args += ['-O2']



class ParallelBuildExt(build_ext):
    """Compile the sources of an extension in parallel.

    setuptools' ``-j`` builds separate extensions in parallel, and _pymisha is one
    extension of some 80 sources, so on its own it compiles them one at a time. Here
    ``-j N`` is the number of compilers run at once (``-j 1``: one at a time); without
    it, the CPUs this process may run on, at most 16.
    """

    def build_extensions(self):
        jobs = self.parallel
        if not isinstance(jobs, int) or isinstance(jobs, bool):
            # the CPUs this process may run on (a batch job's share), not the machine's
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            jobs = min(cpus or 1, 16)
        one_by_one = self.compiler.compile

        def compile(sources, *args, **kwargs):
            if jobs <= 1 or len(sources) <= 1:
                return one_by_one(sources, *args, **kwargs)
            objects = one_by_one(sources[:1], *args, **kwargs)  # creates the build directories
            pool = ThreadPoolExecutor(jobs)
            try:
                futures = [pool.submit(one_by_one, [src], *args, **kwargs) for src in sources[1:]]
                for future in futures:      # in order, for the link
                    objects += future.result()
            finally:    # a failed compile cancels those not started yet
                pool.shutdown(cancel_futures=True)
            return objects

        self.compiler.compile = compile
        super().build_extensions()


setup(
    cmdclass={'build_ext': ParallelBuildExt},
    ext_modules=[
        Extension('_pymisha',
            sources=src_files,
            include_dirs=[numpy.get_include(), 'src', 'src/shims'],
            libraries=['z'],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        ),
    ],
    zip_safe=False,
)
