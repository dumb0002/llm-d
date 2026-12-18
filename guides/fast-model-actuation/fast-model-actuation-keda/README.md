# Fast Model Actuation + KEDA Autoscaling

## Overview

This guide combines [Fast Model Actuation (FMA)](../README.md) with **scale-from-zero autoscaling via KEDA** for two models, set by `MODEL_A` and `MODEL_B` (`Qwen/Qwen3-8B` and `Qwen/Qwen3-14B` by default), behind one Gateway endpoint. A client names the model in the request body and needs no other configuration: the **Inference Payload Processor (IPP)** reads the body's `model` field and sets a routing header, and the Gateway's `HTTPRoute`s match that header to send the request to the model's `InferencePool`.

Each model has its own `InferencePool` and Endpoint Picker (EPP), since a pool serves one base model, and its own KEDA `ScaledObject`. Each `ScaledObject` scales that model's FMA `server-requesting` Deployment on its EPP's flow-control metrics, all the way down to **zero** when the model is idle and back up on the first queued request. Each requesting pod reserves a GPU and drives the FMA controllers to bring a vLLM instance online via a **hot or warm start**; scaling to zero releases the GPU and puts the vLLM to sleep.
(See the [FMA guide](../README.md#actuation-paths) for what hot and warm start mean.)

Both models share one FMA `LauncherConfig`, and each node runs two launcher pods, one per model, so a model's vLLM instance stays asleep on its node while the other model is served, and wakes when the next request asks for it.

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
| Requester replicas       | Per model: 1 at deploy, 0 once idle (KEDA floor) … 2 (KEDA ceiling) |
| Scale-to-zero delay      | `cooldownPeriod: 30` + HPA 30s stabilization (shortened for the guide) |
| Launcher count           | 2 per node chosen by `PLACEMENT` (default: every GPU node), up to 2 vLLM instances each |
| GPUs per requester pod   | 1                                                            |
| Scale metric             | `llm_d_epp_flow_control_queue_size` per pool (threshold `1`, activation `0`) |
| Autoscaler               | One KEDA `ScaledObject` → HPA per requester Deployment (scale-from-zero) |

## Prerequisites

This guide assumes an OpenShift cluster with NVIDIA GPU nodes and the following cluster-wide components. If you are starting from an existing llm-d deployment, the Gateway API Inference Extension CRDs may already be installed and you can skip that step.

- Have the [proper client tools installed on your local system](../../../helpers/client-setup/README.md) to use this guide.

- **Istio with the Gateway API Inference Extension enabled** — The Gateway is Istio's, and Istio calls each `InferencePool`'s EPP only when `istiod` runs with `ENABLE_GATEWAY_API_INFERENCE_EXTENSION=true`. See [Istio](../../../docs/infrastructure/gateway/istio.md). IPP's chart supports the `istio` and `gke` providers, so this guide uses Istio.

- **OpenShift user-workload monitoring** — Thanos Querier must scrape the EPPs through the `ServiceMonitor`s the router releases create. See [autoscaling prerequisites](../../workload-autoscaling/README.md#prerequisites) and [Prometheus Setup Guide](../../../docs/operations/observability/setup.md). This includes [KEDA installation](../../workload-autoscaling/README.md#kubernetes-metrics-adapter) (on OpenShift, the Custom Metrics Autoscaler Operator).

- **EPP flow control enabled** — The `llm_d_epp_flow_control_queue_size` metric KEDA scales on requires the EPP flow control feature gate; it is also what makes an incoming request enqueue (rather than fail fast) when its pool has no ready backend yet, which is what lets this guide scale from zero. This guide's router values enable the `flowControl` gate for you (applied in [step 6](#6-deploy-one-llm-d-router-per-model)), so no extra action is needed. See [EPP Flow Control](../../../docs/architecture/router/flow-control.md) for details on flow control behavior.

- **GPU and memory capacity** — Two GPUs for the two requester pods at deploy time, and node memory for two launchers on each node the launchers run on. Each launcher requests 16 GiB and may grow to its 96 GiB limit while it holds sleeping weights (see [`modelserver/shared`](./modelserver/shared/kustomization.yaml)).

- Checkout llm-d repo:

<!-- guide:prerequisites.clone start -->
<!-- llm-d-cicd:skip start -->
```bash
export BRANCH=main
git clone https://github.com/llm-d/llm-d.git && cd llm-d && git checkout ${BRANCH}
```
<!-- llm-d-cicd:skip end -->
<!-- guide:prerequisites.clone end -->

- Set the guide specific environment variables. To serve other models, set `MODEL_A` and `MODEL_B` to their Hugging Face IDs; see [Choosing the models](#choosing-the-models). To choose the nodes the model servers run on, set `PLACEMENT`; see [Placing the model servers](#placing-the-model-servers). To keep downloaded models across launcher pods, set `MODEL_CACHE=pvc`; see [Caching the models](#caching-the-models).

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

The guide has two fixed model slots, `model-a` and `model-b`, and every Kubernetes object it creates for a model is named after its slot: `fma-isc-model-a`, `fma-requester-model-a`, the `fma-keda-model-a` router release and `InferencePool`, the `model-a` `HTTPRoute` and the `fast-model-actuation-keda-model-a` `ScaledObject`. `MODEL_A` and `MODEL_B` set the Hugging Face model each slot serves. The `modelserver` and `routing` steps pipe their manifests through `envsubst`, which writes the two values into the vLLM `--model` option, the IPP model registrations and the `HTTPRoute` header matches. No other file changes.

The two models must fit together on the hardware:

- **GPU memory** — Each `InferenceServerConfig` runs vLLM with `--gpu-memory-utilization 0.8`, and a sleeping instance of the other model shares that GPU.
- **Launcher memory** — A sleeping instance's weights move into the launcher's main memory, and the launcher's 96 GiB limit ([`modelserver/shared`](./modelserver/shared/kustomization.yaml)) must hold both models' weights at once.

### Placing the model servers

`PLACEMENT` chooses the nodes the launcher pods and both requester Deployments run on. The dual-pods controller binds each requester to a launcher on the requester's own node, so a requester and its vLLM instance always share a node.

| `PLACEMENT`           | Launchers                                         | Requesters                                   | Also set |
| --------------------- | ------------------------------------------------- | -------------------------------------------- | -------- |
| `gpu-nodes` (default) | Two on every node labelled `nvidia.com/gpu.present=true` | Any node with a free GPU              | — |
| `nodes`               | Two on each listed node                           | Only the listed nodes                        | `PLACEMENT_NODES` |
| `taint`               | Two on each GPU node with the taint, tolerating it | Only those nodes, tolerating the taint      | `PLACEMENT_TAINT_KEY`, `PLACEMENT_TAINT_VALUE` |

A pod cannot select nodes by taint, so with `PLACEMENT=taint` the `modelserver` step looks up the GPU nodes tainted `PLACEMENT_TAINT_KEY=PLACEMENT_TAINT_VALUE`, with any effect, and pins to them by name. Both modes add a `kubernetes.io/hostname` match to the `LauncherPopulationPolicy` and to the requesters' node affinity ([`placement/`](./placement)). The chosen nodes need two free GPUs between them, one per requester at deploy time. The step fails if a listed node does not exist or no GPU node carries the taint.

For example, to run on two named nodes:

<!-- llm-d-cicd:skip start -->
```bash
export PLACEMENT=nodes
export PLACEMENT_NODES="gpu-node-1,gpu-node-2"
```
<!-- llm-d-cicd:skip end -->

Or on the GPU nodes tainted `nvidia.com/gpu=reserved`:

<!-- llm-d-cicd:skip start -->
```bash
export PLACEMENT=taint
export PLACEMENT_TAINT_KEY=nvidia.com/gpu
export PLACEMENT_TAINT_VALUE=reserved
```
<!-- llm-d-cicd:skip end -->

### Caching the models

Each launcher pod mounts a `model-cache` volume at `/model-cache`, holding the Hugging Face cache (`HF_HOME`) and vLLM's `torch.compile` cache (`VLLM_CACHE_ROOT`) for every vLLM instance it runs. `MODEL_CACHE` chooses the volume:

| `MODEL_CACHE`    | Volume | A new launcher pod |
| ---------------- | ------ | ------------------ |
| `none` (default) | An `emptyDir` per launcher pod | Downloads and compiles each model again |
| `pvc`            | The PersistentVolumeClaim `MODEL_CACHE_PVC` (default `fma-model-cache`), shared by every launcher | Reads the weights and compiled graphs another launcher already stored |

With `pvc`, the `model_cache` step creates the claim from [`model-cache/pvc.yaml`](./model-cache/pvc.yaml): `MODEL_CACHE_SIZE` (default `100Gi`), `MODEL_CACHE_STORAGE_CLASS` (default: the cluster's default StorageClass) and `MODEL_CACHE_ACCESS_MODE` (default `ReadWriteMany`, which launchers on different nodes need; `ReadWriteOnce` works only when `PLACEMENT=nodes` names a single node). Cleanup leaves the claim in place, so the next deployment starts from the cached models.

<!-- llm-d-cicd:skip start -->
```bash
export MODEL_CACHE=pvc
```
<!-- llm-d-cicd:skip end -->

To delete the cache:

<!-- llm-d-cicd:skip start -->
```bash
kubectl delete pvc ${MODEL_CACHE_PVC} -n ${NAMESPACE}
```
<!-- llm-d-cicd:skip end -->

> [!NOTE]
> **Fast Model Actuation** — This guide reuses the base [Fast Model Actuation guide](../README.md)'s `LauncherConfig`, `LauncherPopulationPolicy` and server-requesting `Deployment` as a kustomize base, adds one `InferenceServerConfig` per model, and stands up its own FMA controllers. You do not need to deploy the base guide separately.

## Installation Instructions

At minimum, the user running these commands needs rights to create and manage CRDs, ClusterRoles, ClusterRoleBindings, KEDA `ScaledObject`s, Gateway API and Istio resources, and Helm releases across namespaces.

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

The FMA controllers need cluster-level access to list nodes (for the launcher-populator) and namespace-level access for launcher pods to patch their own pod state. In addition, KEDA needs a metrics-reader ServiceAccount bound to `cluster-monitoring-view` so OpenShift's Thanos Querier authorizes its trigger queries.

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

> [!NOTE]
> Only the `fma-node-viewer` **ClusterRole** is created here. The matching **ClusterRoleBinding** is created by the FMA Helm chart in the next step, via `--set global.nodeViewClusterRole=fma-node-viewer`.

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

Deploy the `llm-d-inference-gateway` Gateway from the [Istio gateway recipe](../../recipes/gateway/istio/kustomization.yaml). Its in-cluster Service is of type `ClusterIP`; the verification step reads the Gateway's address from its status.

<!-- guide:deploy.inference_gateway start -->
```bash
kubectl apply -k ${REPO_ROOT}/guides/recipes/gateway/istio -n ${NAMESPACE}

kubectl wait --for=condition=Programmed gateway/llm-d-inference-gateway \
  -n ${NAMESPACE} --timeout=300s
```
<!-- guide:deploy.inference_gateway end -->

### 5. Deploy the Inference Payload Processor

IPP runs on the Gateway as an external processor, ahead of route matching. Its default configuration copies the body's `model` field into `X-Gateway-Model-Name` and, through the `base-model-to-header` plugin, sets `X-Gateway-Base-Model-Name` to the base model that name is registered under. The registrations are ConfigMaps labelled `inference.llm-d.ai/ipp-managed: "true"`, applied in [step 7](#7-route-each-model-to-its-pool). See the [IPP repository](https://github.com/llm-d/llm-d-inference-payload-processor) and [Multi-Model Routing](../../multi-model-routing/README.md).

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

Each release creates an EPP and an `InferencePool` named `fma-keda-<slot>`, where `<slot>` is `model-a` or `model-b`. The shared values ([`router/common.values.yaml`](./router/common.values.yaml)) enable the EPP `flowControl` feature gate, so the flow-control queue-depth metric is emitted for KEDA to scale on and requests enqueue when no backend is ready yet, and point the pool at the requesters' TCP proxy on port 8000. The per-slot values add the slot's `llm-d.ai/model` label to the pool selector. The [monitoring values](../../recipes/router/features/monitoring.values.yaml) create a `ServiceMonitor` for each EPP, and `provider.name=istio` adds a `DestinationRule` for Istio's TLS connection to the EPP.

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

Apply the IPP model registrations and one `HTTPRoute` per model from [`routing/`](./routing/kustomization.yaml):

| Request body `model` | IPP header `X-Gateway-Base-Model-Name` | `HTTPRoute` | `InferencePool` |
| -------------------- | -------------------------------------- | ----------- | --------------- |
| `${MODEL_A}`         | `${MODEL_A}`                           | `model-a`   | `fma-keda-model-a` |
| `${MODEL_B}`         | `${MODEL_B}`                           | `model-b`   | `fma-keda-model-b` |

A request whose `model` is not registered gets an empty header and matches no route. Each route's 600s request timeout covers a request that waits in the EPP's queue during a scale-from-zero.

<!-- guide:deploy.routing start -->
```bash
kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/routing \
  | envsubst '${MODEL_A} ${MODEL_B}' \
  | kubectl apply -n ${NAMESPACE} -f -
```
<!-- guide:deploy.routing end -->

### 8. Deploy the Model Servers (Dual Pods)

Apply the FMA custom resources and both requester Deployments in a single apply from [`modelserver/`](./modelserver/kustomization.yaml), or from [`placement/nodes`](./placement/nodes/kustomization.yaml) or [`placement/taint`](./placement/taint/kustomization.yaml) when `PLACEMENT` selects nodes:

- `shared/` — the base guide's `LauncherConfig` and `LauncherPopulationPolicy`. The policy keeps two launchers on each node, the `LauncherConfig` allows two vLLM instances per launcher, and its launcher memory limit holds both models' weights while they sleep.
- `models/model-a/`, `models/model-b/` — the slot's `InferenceServerConfig` (`fma-isc-<slot>`, running `${MODEL_A}` or `${MODEL_B}`, with `--gpu-memory-utilization 0.8` so a sleeping instance of the other model fits on the same GPU) and its requester Deployment (`fma-requester-<slot>`, labelled `llm-d.ai/model: <slot>`).

This creates 1 [server-requesting pod](../README.md#overview) per model, each reserving a GPU, and the FMA controllers bind each to a [launcher pod](../README.md#overview) that runs the vLLM instance. KEDA takes over the replica counts in [step 9](#9-enable-scale-from-zero-autoscaling-keda).

First set up the launchers' [model cache](#caching-the-models) volume:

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

Then apply the model servers:

<!-- guide:deploy.modelserver start -->
```bash
# only when PLACEMENT=gpu-nodes:
kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/modelserver \
  | envsubst '${MODEL_A} ${MODEL_B} ${MODEL_CACHE_VOLUMES_JSON}' \
  | kubectl apply -n ${NAMESPACE} -f -

# only when PLACEMENT=nodes:
[ -n "${PLACEMENT_NODES//[, ]/}" ] \
  || { echo "PLACEMENT=nodes needs PLACEMENT_NODES" >&2; exit 1; }
kubectl get node ${PLACEMENT_NODES//,/ } -o name
export PLACEMENT_NODES_JSON="[$(printf '"%s",' ${PLACEMENT_NODES//,/ } | sed 's/,$//')]"

kubectl kustomize ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/placement/nodes \
  | envsubst '${MODEL_A} ${MODEL_B} ${MODEL_CACHE_VOLUMES_JSON} ${PLACEMENT_NODES_JSON}' \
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
  | envsubst '${MODEL_A} ${MODEL_B} ${MODEL_CACHE_VOLUMES_JSON} ${PLACEMENT_NODES_JSON} ${PLACEMENT_TAINT_KEY} ${PLACEMENT_TAINT_VALUE}' \
  | kubectl apply -n ${NAMESPACE} -f -

kubectl rollout status deployment/fma-requester-model-a -n ${NAMESPACE} --timeout=1800s
kubectl rollout status deployment/fma-requester-model-b -n ${NAMESPACE} --timeout=1800s
```
<!-- guide:deploy.modelserver end -->

### 9. Enable Scale-from-Zero Autoscaling (KEDA)

Apply the KEDA layer from [`keda/`](./keda/kustomization.yaml): one `ScaledObject` per model, built from the [`keda-epp`](../../workload-autoscaling/keda-epp) queue `ScaledObject` and pointed at Thanos Querier, plus the `TriggerAuthentication` and metrics-reader ServiceAccount + token they share. The service-ca operator injects the Thanos CA into the token Secret, so **no `prometheus-token` copy is required**.

| `ScaledObject`                         | Scales                     | Query                                                                     |
| -------------------------------------- | -------------------------- | ------------------------------------------------------------------------- |
| `fast-model-actuation-keda-model-a`   | `fma-requester-model-a`   | `sum(llm_d_epp_flow_control_queue_size{inference_pool="fma-keda-model-a"})`  |
| `fast-model-actuation-keda-model-b`  | `fma-requester-model-b`  | `sum(llm_d_epp_flow_control_queue_size{inference_pool="fma-keda-model-b"})` |

No traffic has arrived yet, so both EPP flow-control queues read 0 and KEDA scales both requester Deployments to zero, deleting their server-requesting pods — releasing the GPUs and putting the vLLM instances to sleep, while the launchers stay running. The second wait blocks until both replica counts reach **0**, about a minute each with this guide's shortened delays (`cooldownPeriod` 30s, then the HPA's 30s stabilization window):

<!-- guide:deploy.keda start -->
```bash
kubectl apply -n ${NAMESPACE} -k ${REPO_ROOT}/guides/fast-model-actuation/${GUIDE_NAME}/keda

for slot in model-a model-b; do
  kubectl wait --for=condition=Ready --timeout=120s \
    scaledobject/${GUIDE_NAME}-${slot} -n ${NAMESPACE}
done

for slot in model-a model-b; do
  kubectl wait --for=jsonpath='{.spec.replicas}'=0 \
    deployment/fma-requester-${slot} -n ${NAMESPACE} --timeout=240s
done

kubectl get deployment fma-requester-model-a fma-requester-model-b -n ${NAMESPACE}
```
<!-- guide:deploy.keda end -->

> [!NOTE]
> Thanos Querier answers for every namespace, and each query matches on `inference_pool` alone. A second copy of this guide in another namespace on the same cluster creates pools with the same names, so its queues add to these triggers. Run one copy per cluster at a time, or add a `namespace` label to the queries in `keda/models/<slot>/kustomization.yaml`.

## Verification

### 1. Get the Address of the Gateway

<!-- guide:verify.endpoint.gateway start -->
```bash
export GATEWAY_HOST=$(kubectl get gateway llm-d-inference-gateway -n ${NAMESPACE} \
  -o jsonpath='{.status.addresses[0].value}')
```
<!-- guide:verify.endpoint.gateway end -->

### 2. Send a Test Request per Model

Send one completion request per model to the Gateway. Each request carries only the model name in its body. KEDA scaled both pools to 0 in step 9, so each request is the demand signal that scales its own model back up: the EPP of the pool the route selects holds it in the flow-control queue while KEDA scales that requester 0 → 1 and FMA brings vLLM up, then serves it. Each request blocks through the whole transition, so expect each to take up to a few minutes. The check fails unless the response's `model` is the model the request named.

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

**To watch the scale-up while it runs**, from another terminal:

<!-- llm-d-cicd:skip start -->
```bash
kubectl get deployment fma-requester-model-a fma-requester-model-b -n ${NAMESPACE} -w
```
<!-- llm-d-cicd:skip end -->

> [!NOTE]
> A scale-up from zero should be a [hot start](../README.md#actuation-paths) — the fast path, waking the vLLM instance that step 9 put to sleep. For a `Qwen/Qwen3-32B` it takes 4.0 s mean pod startup against 85.3 s for a warm start ([benchmark results](./benchmark-results/qwen3-32b-h100/README.md#queue-based-autoscaling)). Which path you get depends on GPU assignment; see [wake latency](../README.md#3-demonstrate-sleepwake) in the FMA guide.

## Cleanup

To remove all deployed components:

> [!WARNING]
> **Order matters.** Delete the KEDA `ScaledObject`s first (so the HPAs stop scaling the requesters), then the model-server CRs and the requester Deployments, then wait for pods to drain while the dual-pods controller is still running to strip their finalizers, and only then remove the controllers. Removing the controller before the pods drain leaves finalizer-bound pods stuck in `Terminating` forever.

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

## Benchmarking Reports

Empirical benchmark reports measuring what FMA is worth under KEDA autoscaling, each for a single model behind a standalone router. On identical hardware, each compares a **Baseline** of EPP + KEDA alone — no FMA, so every scale-up loads the model cold — against two FMA paths: **Warm** (new vLLM instance on a running launcher) and **Hot** (wake a sleeping vLLM).

- [Qwen/Qwen3-14B on H100 and vLLM](./benchmark-results/qwen3-14b-h100/README.md) — queue-based autoscaling trigger
- [Qwen/Qwen3-32B on H100 and vLLM](./benchmark-results/qwen3-32b-h100/README.md) — saturation-based and queue-based autoscaling triggers
