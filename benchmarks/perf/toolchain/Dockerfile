# The toolchain the committed instruction counts (benchmarks/perf/baselines/instructions.json) are
# made with: Ubuntu 24.04 by digest, every apt package from Ubuntu's archive as it stood at
# SNAPSHOT, and the harness's Python packages from requirements-ci.txt, each file by its hash.
# .github/workflows/perf_toolchain_image.yml publishes it; the benchmark job of
# build_and_test_ubuntu.yml runs in it by digest, so no job downloads a package. A toolchain update
# changes SNAPSHOT (or the base image), publishes a new image, and moves the job's digest together
# with new counts. Build context: benchmarks/perf.
FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b

ARG SNAPSHOT=20261127T000000Z
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

COPY requirements-ci.txt /opt/requirements-ci.txt

# The archives answer 503 at times: apt retries each file with a growing delay, and each apt command
# is retried whole; a rerun fetches only what is not yet in apt's cache. The snapshot is served over
# HTTPS, which the bare image cannot check yet: certificates first, from the image's own archive
# (they are not part of what a count depends on); then the snapshot, as configuration, so it holds
# for every apt command, pinned above everything else, so whatever the certificates' install
# brought in newer is taken back to the snapshot's version too.
RUN echo 'Acquire::Retries "8";' > /etc/apt/apt.conf.d/50retries \
 && retry() { for n in 1 2 3; do "$@" && return 0; echo "attempt $n failed: $*"; sleep $((n * 30)); done; return 1; } \
 && retry apt-get update \
 && retry apt-get install -y --no-install-recommends ca-certificates \
 && echo "APT::Snapshot \"$SNAPSHOT\";" > /etc/apt/apt.conf.d/50snapshot \
 && printf 'Package: *\nPin: origin "snapshot.ubuntu.com"\nPin-Priority: 1001\n' > /etc/apt/preferences.d/50snapshot \
 && retry apt-get update \
 && retry apt-get dist-upgrade -y --allow-downgrades \
 && retry apt-get install -y --allow-downgrades --no-install-recommends build-essential \
      cmake ninja-build libtiff-dev libdeflate-dev valgrind git python3 python3-venv \
 && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb

# the complete set, each file by its hash: nothing resolved or rebuilt
RUN python3 -m venv /opt/perfsuite \
 && /opt/perfsuite/bin/pip install --no-cache-dir --no-deps --require-hashes -r /opt/requirements-ci.txt \
 && /opt/perfsuite/bin/pip check

ENV PATH=/opt/perfsuite/bin:$PATH
