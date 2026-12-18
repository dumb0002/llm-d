#!/usr/bin/env bash
# Drives the warm/hot start demo. Each phase sets how many replicas each model's
# load asks for: one inference-perf Job of KEDA_RUNNING_TARGET concurrent
# requests per replica, so KEDA (KEDA_METRIC=running) scales to that count.
# Models that shrink go first, so the GPUs they free are ready for the others.
set -euo pipefail
: "${NAMESPACE:?}" "${GATEWAY_HOST:?}" "${MODEL_A:?}" "${MODEL_B:?}"
KEDA_RUNNING_TARGET=${KEDA_RUNNING_TARGET:-8}
A_PHASES=(${A_PHASES:-7 2 5})
B_PHASES=(${B_PHASES:-0 5 2})
PHASE_SECONDS=${PHASE_SECONDS:-300}
SETTLE_SECONDS=${SETTLE_SECONDS:-45}
((${#A_PHASES[@]} == ${#B_PHASES[@]})) || { echo "A_PHASES and B_PHASES need the same length" >&2; exit 1; }
JOB=$(cd "$(dirname "$0")/.." && pwd)/inference-perf.yaml
MAX=$(printf '%s\n' "${A_PHASES[@]}" "${B_PHASES[@]}" | sort -n | tail -1)

# load <slot> <model> <replicas>: keep Jobs 1..replicas, delete the rest.
load() {
  local slot=$1 model=$2 n=$3 i
  for ((i = n + 1; i <= MAX; i++)); do
    kubectl delete job,configmap "inference-perf-${slot}-${i}" -n "${NAMESPACE}" \
      --ignore-not-found --wait=false >/dev/null
  done
  for ((i = 1; i <= n; i++)); do
    SLOT="${slot}-${i}" MODEL="${model}" CONCURRENCY="${KEDA_RUNNING_TARGET}" NUM_REQUESTS=1000000 \
      envsubst '${SLOT} ${MODEL} ${GATEWAY_HOST} ${CONCURRENCY} ${NUM_REQUESTS}' < "${JOB}" \
      | kubectl apply -n "${NAMESPACE}" -f - >/dev/null
  done
}

# Start with no model-b instance, so each of its phase-2 starts is warm: wait
# for model-b to scale to zero, then delete the launcher holding its sleeping
# instance (the populator replaces it empty).
kubectl wait --for=jsonpath='{.spec.replicas}'=0 deployment/fma-requester-model-b \
  -n "${NAMESPACE}" --timeout=300s
kubectl get pods -n "${NAMESPACE}" -l dual-pods.llm-d.ai/sleeping=true \
  -o jsonpath='{range .items[*]}{.metadata.name} {.metadata.annotations.dual-pods\.llm-d\.ai/vllm-config}{"\n"}{end}' \
  | awk '/"isc-name":"fma-isc-model-b"/ {print $1}' > /tmp/fma-demo-launchers
if [ -s /tmp/fma-demo-launchers ]; then
  xargs kubectl delete pod -n "${NAMESPACE}" < /tmp/fma-demo-launchers
else
  echo "no sleeping model-b launcher found; a phase-2 start may be hot" >&2
fi

prev_a=0 prev_b=0
for p in "${!A_PHASES[@]}"; do
  a=${A_PHASES[p]} b=${B_PHASES[p]}
  echo "== phase $((p + 1)): ${MODEL_A} x${a}, ${MODEL_B} x${b}"
  shrunk=false
  if ((a < prev_a)); then load model-a "${MODEL_A}" "${a}"; shrunk=true; fi
  if ((b < prev_b)); then load model-b "${MODEL_B}" "${b}"; shrunk=true; fi
  if ${shrunk} && ((a > prev_a || b > prev_b)); then sleep "${SETTLE_SECONDS}"; fi
  load model-a "${MODEL_A}" "${a}"
  load model-b "${MODEL_B}" "${b}"
  prev_a=${a} prev_b=${b}
  sleep "${PHASE_SECONDS}"
done
echo "== done: stopping the load"
load model-a "${MODEL_A}" 0
load model-b "${MODEL_B}" 0
