FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/app/.numba-cache \
    OMP_NUM_THREADS=4

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY order.py ./
COPY frame_order ./frame_order
COPY examples ./examples

# Compile the numba kernels now, so a run does not pay for it.
RUN python order.py examples/digits > /dev/null

CMD ["python", "order.py", "/frames"]
