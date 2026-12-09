import os

# numpy's OpenBLAS would start one (idle) thread per core at import, but the detector does no BLAS work.
# Must be set before numpy is imported. An explicitly set value takes precedence.
# Do not set MKL_NUM_THREADS / OMP_NUM_THREADS here: torch derives its default thread count from them,
# which would make inference on device 'cpu' single-threaded.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from objectdetector import run_stage

if __name__ == '__main__':
    run_stage()
