#!/bin/bash
# Usage: ./docker_build.sh [cuda|openvino|cpu]   (default: cuda)
set -euo pipefail

VARIANT=${1:-cuda}
case "$VARIANT" in
    cuda|openvino|cpu) ;;
    *) echo "Unknown variant '$VARIANT' (expected cuda, openvino or cpu)" >&2; exit 1 ;;
esac

# The Dockerfile's default (ARG CV_BASE_TAG=<version>-cuda) holds the base image version, only the variant suffix changes
CV_BASE_VERSION=$(sed -n 's/^ARG CV_BASE_TAG=\(.*\)-cuda$/\1/p' Dockerfile)

poetry export -o requirements.txt --without-hashes

docker build --build-arg CV_BASE_TAG="${CV_BASE_VERSION}-${VARIANT}" -t "starwitorg/sae-object-detector:local-${VARIANT}" .

# Run with other components from the SAE compose project (set redis host to `redis`):
# `docker run -it --rm --network sae -v $(pwd)/settings.yaml:/code/settings.yaml starwitorg/sae-object-detector:local-cuda`
