# Fast Model Actuation + KEDA Autoscaling

## Overview

[Fast Model Actuation (FMA)](../README.md) with KEDA autoscaling for two models (`MODEL_A`, `MODEL_B`; default `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`) behind one Gateway. The **Inference Payload Processor (IPP)** turns the request body's `model` into a header, and one `HTTPRoute` per model sends it to that model's `InferencePool` and EPP.

KEDA scales each model's FMA requester Deployment on its EPP's flow-control queue, optionally down to zero. Each requester reserves a GPU and gets a vLLM instance by a [hot or warm start](../README.md#actuation-paths); scaling down puts vLLM to sleep. Each node runs two launchers, one per model.

```text
client  {"model": "<MODEL_B>", ...}
   |
   v
Gateway llm-d-inference-gateway (Istio)
   |-- IPP: body "model" -> header X-Gateway-Base-Model-Name: <MODEL_B>
   |-- HTTPRoute model-b matches the header
   v
InferencePool fma-keda-model-b -- EPP (flow control) -- KEDA scales fma-requester-model-b
   v
requester pod -> launcher pod (vLLM: MODEL_B awake, MODEL_A asleep)
```

## Configuration

| Parameter                | Value                                                        |
| ------------------------ | ------------------------------------------------------------ |
| Models                   | `MODEL_A` (default [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)), `MODEL_B` (default [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)) |
| Platform                 | OpenShift, with Istio as the Gateway implementation          |
| Request routing          | IPP (`base-model-to-header`) + one `HTTPRoute` per model      |
| Router                   | llm-d-router-gateway, one release per model (EPP `flowControl` enabled) |
| Requester replicas       | Per model: `KEDA_MIN_REPLICAS` (default 1; 0 = scale-from-zero) … `KEDA_MAX_REPLICAS` (default 2) |
| Scaling delays           | Scale-up: none; scale-down: HPA 10s stabilization, plus `cooldownPeriod: 10` to reach 0 (shortened for demos) |
| Launchers                | `LAUNCHER_COUNT` (default 2) per node chosen by `PLACEMENT`, up to 2 vLLM instances each |
| GPUs per requester pod   | 1                                                            |
| Scale metric             | `KEDA_METRIC`: `running` (default) = `llm_d_epp_request_running` per model, `KEDA_RUNNING_TARGET` (default 8) per replica; `queue` = `llm_d_epp_flow_control_queue_size` per pool, threshold `1` |
| Autoscaler               | One KEDA `ScaledObject` per requester Deployment |

## Prerequisites

OpenShift with NVIDIA GPU nodes, plus:

- [Client tools](../../../helpers/client-setup/README.md).
- **Istio** with `ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true` on `istiod` ([Istio](../../../docs/infrastructure/gateway/istio.md)).
- **User-workload monitoring and KEDA** (Custom Metrics Autoscaler Operator); see [autoscaling prerequisites](../../workload-autoscaling/README.md#prerequisites).
- **Capacity** — Two free GPUs, and node memory for two launchers per node (16 GiB request, 96 GiB limit each).

The router values enable EPP [flow control](../../../docs/architecture/router/flow-control.md), which emits the KEDA metric and queues requests while a pool has no ready backend.

- Checkout llm-d repo:

<!-- guide:prerequisites.clone start -->
<!-- llm-d-cicd:skip start -->
```bash
export BRANCH=main
git clone https://github.com/llm-d/llm-d.git && cd llm-d && git checkout ${BRANCH}
```
<!-- llm-d-cicd:skip end -->
<!-- guide:prerequisites.clone end -->

- Set the environment variables ([models](#choosing-the-models), [placement](#placing-the-model-servers), [model cache](#caching-the-models)):

<!-- guide:env.static start -->
```bash
export REPO_ROOT=$(realpath $(git rev-parse --show-toplevel))
export GUIDE_NAME=fast-model-actuation-keda
export NAMESPACE=llm-d-fast-model-actuation-keda
export FMA_VERSION=0.8.0
export FMA_CHART_INSTANCE_NAME=fma
export IPP_VERSION=v1.0.0
export MODEL_A=Qwen/Qwen3-8B
export MODEL_B=Qwen/Qwen3-14B
export PLACEMENT=gpu-nodes # options: gpu-nodes, nodes, taint
export PLACEMENT_NODES=
export PLACEMENT_TAINT_KEY=
export PLACEMENT_TAINT_VALUE=
export MODEL_CACHE=none # options: none, pvc
export MODEL_CACHE_PVC=fma-model-cache
export MODEL_CACHE_SIZE=100Gi
export MODEL_CACHE_STORAGE_CLASS=
export MODEL_CACHE_ACCESS_MODE=ReadWriteMany # options: ReadWriteMany, ReadWriteOnce
export LAUNCHER_COUNT=2
export KEDA_METRIC=running # options: running, queue
export KEDA_RUNNING_TARGET=8
export KEDA_MIN_REPLICAS=1 # options: 0, 1
export KEDA_MAX_REPLICAS=2
export CURL_TEST_IMAGE=cfmanteiga/alpine-bash-curl-jq:latest
```
<!-- guide:env.static end -->

- Source the common guide environment variables (`GAIE_VERSION`, `ROUTER_CHART_VERSION`, `ROUTER_GATEWAY_CHART`, …):

<!-- guide:env.source start -->
```bash
source ${REPO_ROOT}/guides/env.sh
```
<!-- guide:env.source end -->

> [!NOTE]
> Some environment variables are common amongst guides. Inspect the file sourced above so the rest of the guide makes sense.

- Install the Gateway API Inference Extension CRDs:

<!-- guide:prerequisites.gaie start -->
```bash
kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/${GAIE_URL}/v1-manifests.yaml
```
<!-- guide:prerequisites.gaie end -->

- Confirm KEDA is installed:

<!-- guide:prerequisites.keda start -->
```bash
# KEDA (or, on OpenShift, the Custom Metrics Autoscaler Operator) must be
# installed cluster-wide before this guide runs.
kubectl get crd scaledobjects.keda.sh >/dev/null 2>&1 \
  || { echo "KEDA not installed -- see https://keda.sh/docs/latest/deploy/"; exit 1; }
```
<!-- guide:prerequisites.keda end -->

- Create a target namespace for the installation:

<!-- guide:prerequisites.namespace start -->
```bash
kubectl create namespace ${NAMESPACE} --dry-run=client -o yaml | kubectl apply -f -
```
<!-- guide:prerequisites.namespace end -->

### Choosing the models

`MODEL_A` and `MODEL_B` set the Hugging Face model for the slots `model-a` and `model-b`; objects are named after the slot (`fma-requester-model-a`, `fma-keda-model-a`, …). `envsubst` writes the models into the vLLM `--model`, the IPP registrations and the routes. Both models must fit on one GPU at `--gpu-memory-utilization 0.8`, and asleep in the launcher's 96 GiB limit.

### Placing the model servers

`PLACEMENT` chooses the nodes for launchers and requesters:

| `PLACEMENT`           | Launchers                                         | Requesters                                   | Also set |
| --------------------- | ------------------------------------------------- | -------------------------------------------- | -------- |
| `gpu-nodes` (default) | `LAUNCHER_COUNT` on every node labelled `nvidia.com/gpu.present=true` | Any node with a free GPU              | — |
| `nodes`               | `LAUNCHER_COUNT` on each listed node              | Only the listed nodes                        | `PLACEMENT_NODES` |
| `taint`               | `LAUNCHER_COUNT` on each GPU node with the taint, tolerating it | Only those nodes, tolerating the taint      | `PLACEMENT_TAINT_KEY`, `PLACEMENT_TAINT_VALUE` |

`taint` looks up the tainted GPU nodes and pins to them by name ([`placement/`](./placement)). The step fails if a node is missing or no node has the taint. By name:

<!-- llm-d-cicd:skip start -->
```bash
export PLACEMENT=nodes
export PLACEMENT_NODES="gpu-node-1,gpu-node-2"
```
<!-- llm-d-cicd:skip end -->

By taint:

<!-- llm-d-cicd:skip start -->
```bash
export PLACEMENT=taint
export PLACEMENT_TAINT_KEY=nvidia.com/gpu
export PLACEMENT_TAINT_VALUE=reserved
```
<!-- llm-d-cicd:skip end -->

### Caching the models

Launchers keep the Hugging Face and vLLM compile caches on a `model-cache` volume. `MODEL_CACHE=none` (default) uses an `emptyDir`, so each new launcher downloads again. `MODEL_CACHE=pvc` creates a shared claim ([`model-cache/pvc.yaml`](./model-cache/pvc.yaml); `MODEL_CACHE_SIZE`, `MODEL_CACHE_STORAGE_CLASS`, `MODEL_CACHE_ACCESS_MODE`) that cleanup keeps.

<!-- llm-d-cicd:skip start -->
```bash
export MODEL_CACHE=pvc
```
<!-- llm-d-cicd:skip end -->

Delete the cache:

<!-- llm-d-cicd:skip start -->
```bash
kubectl delete pvc ${MODEL_CACHE_PVC} -n ${NAMESPACE}
```
<!-- llm-d-cicd:skip end -->

> [!NOTE]
> This guide builds on the [base FMA guide](../README.md)'s manifests and deploys its own FMA controllers; the base guide is not needed.

## Installation Instructions

Requires rights to manage CRDs, cluster RBAC, KEDA, Gateway API and Istio resources, and Helm releases.

### 1. Apply FMA CRDs

<!-- guide:deploy.fma_crds start -->
```bash
kubectl apply --server-side \
  -f "https://raw.githubusercontent.com/llm-d-incubation/llm-d-fast-model-actuation/v${FMA_VERSION}/config/crds.yaml"
kubectl wait --for=condition=Established crd/inferenceserverconfigs.fma.llm-d.ai --timeout=120s
kubectl wait --for=condition=Established crd/launcherconfigs.fma.llm-d.ai --timeout=120s
kubectl wait --for=condition=Established crd/launcherpopulationpolicies.fma.llm-d.ai --timeout=120s
```
<!-- guide:deploy.fma_crds end -->

### 2. Grant RBAC Permissions

Node listing for the FMA controllers, pod-state access for launchers, and `cluster-monitoring-view` for KEDA's metrics reader. The FMA chart creates the `fma-node-viewer` binding in step 3.

<!-- guide:deploy.rbac start -->
```bash
# ClusterRole (cluster-scoped): the FMA controllers list nodes for the launcher-populator.
# Reused verbatim from the base guide (identical RBAC).
kubectl apply -f ${REPO_ROOT}/guides/fast-model-actuation/rbac/clusterrole.yaml

# ServiceAccount + Role (namespaced): the launcher pods run as the
# fma-launcher ServiceAccount so the state-change-reflector sidecar can
# patch its own pod (the dual-pods.llm-d.ai/vllm-instance-signature
# annotation). Reused verbatim from the base guide.
kubectl apply -n ${NAMESPACE} -f ${REPO_ROOT}/guides/fast-model-actuation/rbac/role.yaml

# RoleBinding (namespaced): bind the Role to the fma-launcher ServiceAccount.
# Created imperatively (not from a static manifest) so ${NAMESPACE} drives both the
# binding's namespace and the subject ServiceAccount's namespace.
kubectl create rolebinding fma-launcher-pod-state-writer \
  --role=fma-launcher-pod-state-writer \
  --serviceaccount=${NAMESPACE}:fma-launcher \
  -n ${NAMESPACE} \
  --dry-run=client -o yaml | kubectl apply -f -

# ClusterRoleBinding (cluster-scoped): grant the KEDA metrics-reader
# ServiceAccount cluster-monitoring-view, the role Thanos Querier requires
# to answer KEDA's trigger queries.
kubectl create clusterrolebinding "keda-epp-metrics-reader-monitoring-view-${NAMESPACE}" \
  --clusterrole=cluster-monitoring-view \
  --serviceaccount=${NAMESPACE}:keda-epp-metrics-reader \
  --dry-run=client -o yaml | kubectl apply -f -
```
<!-- guide:deploy.rbac end -->

### 3. Deploy FMA Controllers via Helm

<!-- guide:deploy.fma_controllers start -->
```bash
helm upgrade --install ${FMA_CHART_INSTANCE_NAME} \
  oci://ghcr.io/llm-d-incubation/llm-d-fast-model-actuation/charts/fma-controllers \
  --version ${FMA_VERSION} \
  --set global.nodeViewClusterRole=fma-node-viewer \
  -n ${NAMESPACE}

kubectl wait --for=condition=available --timeout=180s \
  deployment "${FMA_CHART_INSTANCE_NAME}-dual-pods-controller" -n ${NAMESPACE}
kubectl wait --for=condition=available --timeout=120s \
  deployment "${FMA_CHART_INSTANCE_NAME}-launcher-populator" -n ${NAMESPACE}
```
<!-- guide:deploy.fma_controllers end -->

### 4. Deploy the Gateway

`llm-d-inference-gateway` from the [Istio recipe](../../recipes/gateway/istio/kustomization.yaml), with a `ClusterIP` Service.

<!-- guide:deploy.inference_gateway start -->
```bash
kubectl apply -k ${REPO_ROOT}/guides/recipes/gateway/istio -n ${NAMESPACE}

kubectl wait --for=condition=Programmed gateway/llm-d-inference-gateway \
  -n ${NAMESPACE} --timeout=300s
```
<!-- guide:deploy.inference_gateway end -->

### 5. Deploy the Inference Payload Processor

[IPP](https://github.com/llm-d/llm-d-inference-payload-processor) runs on the Gateway before route matching and sets `X-Gateway-Base-Model-Name` from the body's `model`, using the registrations applied in [step 7](#7-route-each-model-to-its-pool).

<!-- guide:deploy.ipp start -->
```bash
export IPP_SRC=$(mktemp -d)
git clone --depth 1 --branch ${IPP_VERSION} \
  https://github.com/llm-d/llm-d-inference-payload-processor.git ${IPP_SRC}

helm upgrade --install ipp ${IPP_SRC}/config/charts/payload-processor \
  --set provider.name=istio \
  --set inferenceGateway.name=llm-d-inference-gateway \
  --set payloadProcessor.image.tag=${IPP_VERSION} \
  -n ${NAMESPACE}

kubectl rollout status deployment/payload-processor -n ${NAMESPACE} --timeout=180s
```
<!-- guide:deploy.ipp end -->

### 6. Deploy One llm-d Router per Model

Each release creates an EPP and `InferencePool` `fma-keda-<slot>` with flow control on ([`router/common.values.yaml`](./router/common.values.yaml)), selecting its slot's requesters on port 8000, plus a `ServiceMonitor`.

<!-- guide:deploy.routers start -->
```bash
for slot in model-a model-b; do
  helm install fma-keda-${slot} \
    ${ROUTER_GATEWAY_CHART} \
    -f ${REPO_ROOT}/guides/recipes/router/base.values.yaml \
    -f ${REPO_ROOT}/guides/recipes/router/features/monitoring.values.yaml \
    -f ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/router/common.values.yaml \
    -f ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/router/${slot}.values.yaml \
    --set provider.name=istio \
    -n ${NAMESPACE} --version ${ROUTER_CHART_VERSION}
done
```
<!-- guide:deploy.routers end -->

### 7. Route Each Model to Its Pool

IPP registrations and one `HTTPRoute` per model ([`routing/`](./routing/kustomization.yaml)):

| Request body `model` | IPP header `X-Gateway-Base-Model-Name` | `HTTPRoute` | `InferencePool` |
| -------------------- | -------------------------------------- | ----------- | --------------- |
| `${MODEL_A}`         | `${MODEL_A}`                           | `model-a`   | `fma-keda-model-a` |
| `${MODEL_B}`         | `${MODEL_B}`                           | `model-b`   | `fma-keda-model-b` |

Unregistered models match no route. The 600s route timeout covers a scale-from-zero.

<!-- guide:deploy.routing start -->
```bash
kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/routing \
  | envsubst '${MODEL_A} ${MODEL_B}' \
  | kubectl apply -n ${NAMESPACE} -f -
```
<!-- guide:deploy.routing end -->

### 8. Deploy the Model Servers (Dual Pods)

[`modelserver/`](./modelserver/kustomization.yaml) holds the shared `LauncherConfig` and `LauncherPopulationPolicy` and, per slot, an `InferenceServerConfig` and a requester Deployment at 1 replica. First the [model cache](#caching-the-models):

<!-- guide:deploy.model_cache start -->
```bash
# only when MODEL_CACHE=none:
export MODEL_CACHE_VOLUMES_JSON='[{"name":"model-cache","emptyDir":{}}]'

# only when MODEL_CACHE=pvc:
if [ -z "${MODEL_CACHE_STORAGE_CLASS}" ]; then
  MODEL_CACHE_STORAGE_CLASS=$(kubectl get storageclass -o jsonpath='{.items[?(@.metadata.annotations.storageclass\.kubernetes\.io/is-default-class=="true")].metadata.name}')
  [ -n "${MODEL_CACHE_STORAGE_CLASS}" ] \
    || { echo "no default StorageClass; set MODEL_CACHE_STORAGE_CLASS" >&2; exit 1; }
fi
export MODEL_CACHE_STORAGE_CLASS

envsubst '${MODEL_CACHE_PVC} ${MODEL_CACHE_SIZE} ${MODEL_CACHE_STORAGE_CLASS} ${MODEL_CACHE_ACCESS_MODE}' \
  < ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/model-cache/pvc.yaml \
  | kubectl apply -n ${NAMESPACE} -f -
export MODEL_CACHE_VOLUMES_JSON="[{\"name\":\"model-cache\",\"persistentVolumeClaim\":{\"claimName\":\"${MODEL_CACHE_PVC}\"}}]"
```
<!-- guide:deploy.model_cache end -->

Then the model servers:

<!-- guide:deploy.modelserver start -->
```bash
[ "${LAUNCHER_COUNT}" -ge 1 ] 2>/dev/null \
  || { echo "LAUNCHER_COUNT must be a positive integer" >&2; exit 1; }

# only when PLACEMENT=gpu-nodes:
kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/modelserver \
  | envsubst '${MODEL_A} ${MODEL_B} ${LAUNCHER_COUNT} ${MODEL_CACHE_VOLUMES_JSON}' \
  | kubectl apply -n ${NAMESPACE} -f -

# only when PLACEMENT=nodes:
[ -n "${PLACEMENT_NODES//[, ]/}" ] \
  || { echo "PLACEMENT=nodes needs PLACEMENT_NODES" >&2; exit 1; }
kubectl get node ${PLACEMENT_NODES//,/ } -o name
export PLACEMENT_NODES_JSON="[$(printf '"%s",' ${PLACEMENT_NODES//,/ } | sed 's/,$//')]"

kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/placement/nodes \
  | envsubst '${MODEL_A} ${MODEL_B} ${LAUNCHER_COUNT} ${MODEL_CACHE_VOLUMES_JSON} ${PLACEMENT_NODES_JSON}' \
  | kubectl apply -n ${NAMESPACE} -f -

# only when PLACEMENT=taint:
[ -n "${PLACEMENT_TAINT_KEY}" ] \
  || { echo "PLACEMENT=taint needs PLACEMENT_TAINT_KEY" >&2; exit 1; }
TAINTED_NODES=$(kubectl get nodes -l nvidia.com/gpu.present=true -o go-template='{{range .items}}{{$n := .metadata.name}}{{range .spec.taints}}{{if and (eq .key "'"${PLACEMENT_TAINT_KEY}"'") (eq (or .value "") "'"${PLACEMENT_TAINT_VALUE}"'")}}{{$n}}{{"\n"}}{{end}}{{end}}{{end}}' | sort -u)
[ -n "${TAINTED_NODES}" ] \
  || { echo "no GPU node is tainted ${PLACEMENT_TAINT_KEY}=${PLACEMENT_TAINT_VALUE}" >&2; exit 1; }
echo "${TAINTED_NODES}"
export PLACEMENT_NODES_JSON="[$(printf '"%s",' ${TAINTED_NODES} | sed 's/,$//')]"

kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/placement/taint \
  | envsubst '${MODEL_A} ${MODEL_B} ${LAUNCHER_COUNT} ${MODEL_CACHE_VOLUMES_JSON} ${PLACEMENT_NODES_JSON} ${PLACEMENT_TAINT_KEY} ${PLACEMENT_TAINT_VALUE}' \
  | kubectl apply -n ${NAMESPACE} -f -

kubectl rollout status deployment/fma-requester-model-a -n ${NAMESPACE} --timeout=1800s
kubectl rollout status deployment/fma-requester-model-b -n ${NAMESPACE} --timeout=1800s
```
<!-- guide:deploy.modelserver end -->

### 9. Enable KEDA Autoscaling

One `ScaledObject` per model, querying Thanos Querier. `KEDA_METRIC` picks the trigger:

| `KEDA_METRIC`       | Overlay                                               | Query (model-a)                                                            | Target per replica |
| ------------------- | ----------------------------------------------------- | -------------------------------------------------------------------------- | ------------------ |
| `running` (default) | [`keda-running/`](./keda-running/kustomization.yaml) | `sum(llm_d_epp_request_running{namespace="${NAMESPACE}", model_name="${MODEL_A}"})` | `KEDA_RUNNING_TARGET` in-flight requests |
| `queue`             | [`keda/`](./keda/kustomization.yaml)                 | `sum(llm_d_epp_flow_control_queue_size{inference_pool="fma-keda-model-a"})` | 1 queued request |

The `ScaledObject`s are `fast-model-actuation-keda-model-a` and `-model-b`, scaling `fma-requester-model-a` and `-model-b`. Scale-up has no stabilization delay.

Replicas range from `KEDA_MIN_REPLICAS` to `KEDA_MAX_REPLICAS`, one GPU each. With `KEDA_MIN_REPLICAS=0` the idle requesters scale to zero (about 30 s) and their vLLM instances sleep.

<!-- guide:deploy.keda start -->
```bash
[ "${KEDA_MAX_REPLICAS}" -ge 1 ] && [ "${KEDA_MAX_REPLICAS}" -ge "${KEDA_MIN_REPLICAS}" ] \
  || { echo "KEDA_MAX_REPLICAS must be at least 1 and at least KEDA_MIN_REPLICAS" >&2; exit 1; }

# only when KEDA_METRIC=queue:
kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/keda \
  | envsubst '${KEDA_MIN_REPLICAS} ${KEDA_MAX_REPLICAS}' \
  | kubectl apply -n ${NAMESPACE} -f -

# only when KEDA_METRIC=running:
[ "${KEDA_RUNNING_TARGET}" -ge 1 ] 2>/dev/null \
  || { echo "KEDA_RUNNING_TARGET must be a positive integer" >&2; exit 1; }
# Quoted: KEDA trigger metadata values are strings.
export KEDA_RUNNING_TARGET_JSON="\"${KEDA_RUNNING_TARGET}\""
kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/keda-running \
  | envsubst '${KEDA_MIN_REPLICAS} ${KEDA_MAX_REPLICAS} ${NAMESPACE} ${MODEL_A} ${MODEL_B} ${KEDA_RUNNING_TARGET_JSON}' \
  | kubectl apply -n ${NAMESPACE} -f -

for slot in model-a model-b; do
  kubectl wait --for=condition=Ready --timeout=120s \
    scaledobject/${GUIDE_NAME}-${slot} -n ${NAMESPACE}
done

# only when KEDA_MIN_REPLICAS=0:
for slot in model-a model-b; do
  kubectl wait --for=jsonpath='{.spec.replicas}'=0 \
    deployment/fma-requester-${slot} -n ${NAMESPACE} --timeout=240s
done

kubectl get deployment fma-requester-model-a fma-requester-model-b -n ${NAMESPACE}
```
<!-- guide:deploy.keda end -->

> [!NOTE]
> The `queue` queries match `inference_pool` across namespaces; run one copy per cluster or add a `namespace` label in `keda/models/<slot>/kustomization.yaml`. The `running` queries are limited to `${NAMESPACE}`.

## Verification

### 1. Get the Address of the Gateway

<!-- guide:verify.endpoint.gateway start -->
```bash
export GATEWAY_HOST=$(kubectl get gateway llm-d-inference-gateway -n ${NAMESPACE} \
  -o jsonpath='{.status.addresses[0].value}')
```
<!-- guide:verify.endpoint.gateway end -->

### 2. Send a Test Request per Model

One request per model through the Gateway; each must return HTTP 200 from the model it named. With `KEDA_MIN_REPLICAS=0` each request first scales its pool up from zero.

> [!NOTE]
> If a model is already scaled to zero, its request can fail with HTTP 503 (`no healthy upstream`): the EPP can pick the new pod before the Gateway has it as an endpoint. Re-run the step once the requester is ready (`kubectl get deployment fma-requester-model-a fma-requester-model-b -n ${NAMESPACE}`).

<!-- guide:verify.tests.request start -->
```bash
kubectl run curl-test --rm -i --restart=Never \
  --image=${CURL_TEST_IMAGE} \
  --namespace="${NAMESPACE}" \
  --pod-running-timeout=180s \
  --env="GATEWAY_HOST=${GATEWAY_HOST}" \
  --env="MODELS=${MODEL_A} ${MODEL_B}" \
  -- /bin/sh -c '
    set -e
    for model in ${MODELS}; do
      echo "== ${model}"
      code=$(curl -sS -o /tmp/body -w "%{http_code}" --max-time 600 \
        -X POST "http://${GATEWAY_HOST}/v1/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\": \"${model}\", \"prompt\": \"The capital of France is,\", \"max_tokens\": 10}")
      echo "HTTP ${code}"
      jq . /tmp/body || cat /tmp/body
      [ "${code}" = "200" ] || { echo "expected HTTP 200, got ${code}" >&2; exit 1; }
      jq -e --arg m "${model}" ".model == \$m" /tmp/body >/dev/null \
        || { echo "response is not from ${model}" >&2; exit 1; }
      jq -e ".choices[0].text | length > 0" /tmp/body >/dev/null \
        || { echo "no completion text in response" >&2; exit 1; }
    done'
```
<!-- guide:verify.tests.request end -->

To watch the requesters:

<!-- llm-d-cicd:skip start -->
```bash
kubectl get deployment fma-requester-model-a fma-requester-model-b -n ${NAMESPACE} -w
```
<!-- llm-d-cicd:skip end -->

> [!NOTE]
> A scale-up wakes the sleeping instance (hot start) only if the requester gets the same GPU; otherwise it is a warm start ([benchmark](./benchmark-results/qwen3-32b-h100/README.md#queue-based-autoscaling)).

### 3. Generate Load with inference-perf

Run an [inference-perf](https://github.com/kubernetes-sigs/inference-perf) Job per model against the Gateway (the nightlies run the same tool through [llm-d-benchmark](https://github.com/llm-d/llm-d-benchmark) with `--harness inference-perf`). Each Job keeps `CONCURRENCY` requests in flight until `NUM_REQUESTS` complete, with the shared-prefix data of llm-d-benchmark's [`shared_prefix_synthetic_heavy`](https://github.com/llm-d/llm-d-benchmark/blob/main/workload/profiles/inference-perf/shared_prefix_synthetic_heavy.yaml.in) profile (4000-token shared prefixes):

<!-- llm-d-cicd:skip start -->
```bash
export CONCURRENCY=8 NUM_REQUESTS=200
for slot in model-a model-b; do
  [ "${slot}" = model-a ] && MODEL=${MODEL_A} || MODEL=${MODEL_B}
  SLOT=${slot} MODEL=${MODEL} envsubst '${SLOT} ${MODEL} ${GATEWAY_HOST} ${CONCURRENCY} ${NUM_REQUESTS}' \
    < ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/inference-perf.yaml \
    | kubectl apply -n ${NAMESPACE} -f -
done
kubectl wait --for=condition=complete job/inference-perf-model-a job/inference-perf-model-b \
  -n ${NAMESPACE} --timeout=1800s
kubectl logs job/inference-perf-model-a -n ${NAMESPACE} | tail -40
kubectl logs job/inference-perf-model-b -n ${NAMESPACE} | tail -40
```
<!-- llm-d-cicd:skip end -->

Delete the Jobs:

<!-- llm-d-cicd:skip start -->
```bash
kubectl delete job,configmap -l app=inference-perf -n ${NAMESPACE}
```
<!-- llm-d-cicd:skip end -->

## Demo: Warm and Hot Starts

[`demo/phases.sh`](./demo/phases.sh) walks the GPUs through three phases (uppercase awake, lowercase asleep; 7 GPUs):

| Phase | GPUs | Shows |
| ----- | ---- | ----- |
| 1 | `A  A  A  A  A  A  A` | Model A on every GPU |
| 2 | `A  A  aB aB aB aB aB` | Warm start: model B starts in launchers holding a sleeping A |
| 3 | `A  A  Ab Ab Ab aB aB` | Hot start: model A wakes on the GPUs model B freed |

Each phase runs one inference-perf Job of `KEDA_RUNNING_TARGET` concurrent requests per replica wanted, so KEDA scales each model to that count. Models that shrink go first, then the script waits `SETTLE_SECONDS` before the others grow. Before phase 1 it waits for both models to scale to zero and replaces the launchers, so they start empty and every phase-2 start of B is warm.

Deploy with the GPUs of one node and these settings:

<!-- llm-d-cicd:skip start -->
```bash
export PLACEMENT=nodes PLACEMENT_NODES=<gpu-node>
export LAUNCHER_COUNT=7 MODEL_CACHE=pvc
export KEDA_METRIC=running KEDA_RUNNING_TARGET=8 KEDA_MIN_REPLICAS=0 KEDA_MAX_REPLICAS=7
```
<!-- llm-d-cicd:skip end -->

Run the phases (`A_PHASES` and `B_PHASES` are replicas per phase; adjust them to the GPUs available):

<!-- llm-d-cicd:skip start -->
```bash
export A_PHASES="7 2 5" B_PHASES="0 5 2" PHASE_SECONDS=300 SETTLE_SECONDS=45
${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/demo/phases.sh
```
<!-- llm-d-cicd:skip end -->

Watch the GPUs and the start type of each requester:

<!-- llm-d-cicd:skip start -->
```bash
kubectl get pods -n ${NAMESPACE} -o wide -w
kubectl logs deployment/fma-dual-pods-controller -n ${NAMESPACE} -f | grep -E -i 'wake|create'
```
<!-- llm-d-cicd:skip end -->

## Grafana (optional)

[`observability/`](./observability/kustomization.yaml) creates a Grafana instance for `${NAMESPACE}` through the cluster's Grafana Operator: a Thanos Querier data source limited to this namespace (tenancy port 9092, `view` on the namespace) and the `llm-d-router`, `llm-d-single-model-overview` and `llm-d-vllm-overview` dashboards. Requires the Grafana Operator (`grafanas.grafana.integreatly.org`) and OpenShift User Workload Monitoring.

Load the dashboard JSON (server-side: the single-model dashboard exceeds the client-side apply annotation limit):

<!-- llm-d-cicd:skip start -->
```bash
DASHBOARDS=${REPO_ROOT}/guides/recipes/observability/grafana/dashboards
kubectl create configmap fma-keda-dashboards -n ${NAMESPACE} \
  --from-file=${DASHBOARDS}/llm-d-router.json \
  --from-file=${DASHBOARDS}/llm-d-single-model-overview.json \
  --from-file=${DASHBOARDS}/llm-d-vllm-overview.json \
  --dry-run=client -o yaml | kubectl apply --server-side -f -
```
<!-- llm-d-cicd:skip end -->

Create Grafana, the data source and the dashboards:

<!-- llm-d-cicd:skip start -->
```bash
kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/observability \
  | envsubst '${NAMESPACE}' \
  | kubectl apply -n ${NAMESPACE} -f -
kubectl get grafana fma-keda-grafana -n ${NAMESPACE}
```
<!-- llm-d-cicd:skip end -->

Open it (user `admin`):

<!-- llm-d-cicd:skip start -->
```bash
echo "https://$(kubectl get route fma-keda-grafana-route -n ${NAMESPACE} -o jsonpath='{.spec.host}')"
kubectl get secret fma-keda-grafana-admin-credentials -n ${NAMESPACE} \
  -o jsonpath='{.data.GF_SECURITY_ADMIN_PASSWORD}' | base64 -d; echo
```
<!-- llm-d-cicd:skip end -->

Remove it:

<!-- llm-d-cicd:skip start -->
```bash
kubectl delete -n ${NAMESPACE} -k ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/observability --ignore-not-found=true
kubectl delete configmap fma-keda-dashboards -n ${NAMESPACE} --ignore-not-found=true
```
<!-- llm-d-cicd:skip end -->

## Cleanup

> [!WARNING]
> Keep the order: the FMA controllers must outlive the pods, or pods stay `Terminating`.

<!-- guide:cleanup start -->
```bash
kubectl delete -n ${NAMESPACE} -k ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/keda --ignore-not-found=true

kubectl delete -n ${NAMESPACE} -k ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/modelserver --ignore-not-found=true

kubectl wait --for=delete pod -l app=fma-requester -n ${NAMESPACE} --timeout=120s

kubectl wait --for=delete pod -l app.kubernetes.io/component=launcher -n ${NAMESPACE} --timeout=120s

helm uninstall ${FMA_CHART_INSTANCE_NAME} -n ${NAMESPACE}

kubectl delete -n ${NAMESPACE} -k ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/routing --ignore-not-found=true

helm uninstall fma-keda-model-a fma-keda-model-b -n ${NAMESPACE}

helm uninstall ipp -n ${NAMESPACE}

kubectl delete -n ${NAMESPACE} -k ${REPO_ROOT}/guides/recipes/gateway/istio --ignore-not-found=true

kubectl delete -n ${NAMESPACE} -f ${REPO_ROOT}/guides/fast-model-actuation/rbac/role.yaml --ignore-not-found=true

kubectl delete rolebinding fma-launcher-pod-state-writer -n ${NAMESPACE} --ignore-not-found=true

kubectl delete clusterrolebinding "keda-epp-metrics-reader-monitoring-view-${NAMESPACE}" --ignore-not-found=true
```
<!-- llm-d-cicd:skip start -->
```bash
kubectl delete -f ${REPO_ROOT}/guides/fast-model-actuation/rbac/clusterrole.yaml --ignore-not-found=true

kubectl delete namespace ${NAMESPACE}

kubectl delete crd inferenceserverconfigs.fma.llm-d.ai launcherconfigs.fma.llm-d.ai launcherpopulationpolicies.fma.llm-d.ai
```
<!-- llm-d-cicd:skip end -->
<!-- guide:cleanup end -->
