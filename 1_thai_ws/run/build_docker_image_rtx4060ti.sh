#!/bin/bash
# Builds bytetrack:rtx4060ti. Can be launched from any directory.
set -e

# Build from the project root: the Dockerfile reads the offline ByteTrack repo there.
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

# BuildKit is needed for the "RUN --mount" steps in the Dockerfile.
DOCKER_BUILDKIT=1 docker build \
    -f "$PROJECT_DIR/1_thai_ws/docker/Dockerfile.rtx4060ti" \
    -t bytetrack:rtx4060ti \
    "$@" \
    "$PROJECT_DIR"
