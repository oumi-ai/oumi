#!/bin/bash
set -e

# Modal version of launch_tests.sh. Needs `pip install oumi[modal]` and Modal
# credentials (`modal token new`, or MODAL_TOKEN_ID and MODAL_TOKEN_SECRET).
# Run it from the repo root. Each job prints its ID; read its logs with
# `oumi launch logs --cloud modal --cluster <ID> --job-id <ID>`.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
E2E_TEST_CONFIG="${SCRIPT_DIR}/modal_e2e_tests_job.yaml"
echo "Using test config: ${E2E_TEST_CONFIG}"

# The job clones this commit from GitHub, so it must be pushed.
export E2E_GIT_REF="${E2E_GIT_REF:-$(git rev-parse HEAD)}"
echo "Testing commit: ${E2E_GIT_REF}"

# The same token the GCP job mounts from ~/.cache/huggingface/token.
HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}"

# Modal clients >=1.0 reject the older image builder some workspaces default to.
export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"

declare -a accelerators_arr=("H100:1" "H100:4")

for CURR_GPU_NAME in "${accelerators_arr[@]}"
do
   echo "Testing with accelerator: ${CURR_GPU_NAME} ..."

   # No `set -x` here, so the token is not printed. No `--cluster` either: each
   # Modal job runs in its own sandbox, named by its job ID.
   oumi launch up \
      --config "${E2E_TEST_CONFIG}" \
      --resources.accelerators="${CURR_GPU_NAME}" \
      --envs.OUMI_GIT_REF="${E2E_GIT_REF}" \
      --envs.HF_TOKEN="${HF_TOKEN}" \
      --detach
done
