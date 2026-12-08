# Fast Model Actuation

[![E2E (OCP GPU)](https://github.com/llm-d/llm-d/actions/workflows/consolidate-status-fast-model-actuation-ibm-acc-gpu-vllm-x.yaml/badge.svg)](https://github.com/llm-d/llm-d/actions/workflows/consolidate-status-fast-model-actuation-ibm-acc-gpu-vllm-x.yaml)
[![E2E (GKE GPU)](https://github.com/llm-d/llm-d/actions/workflows/consolidate-status-fast-model-actuation-gke-acc-gpu-vllm-x.yaml/badge.svg)](https://github.com/llm-d/llm-d/actions/workflows/consolidate-status-fast-model-actuation-gke-acc-gpu-vllm-x.yaml)

## Overview

In Kubernetes, once a Pod has been allocated some GPUs it keeps that exclusive allocation for the rest of the Pod's lifetime. Scaling a model server up or down therefore means creating or destroying whole pods, and each new pod pays a full **cold start** — pull the image, initialize the runtime, load gigabytes of weights, and compile CUDA graphs — before it can serve a single request. On a shared GPU pool, swapping between model variants repeats that cold start on every swap.

Fast Model Actuation (FMA) addresses vLLM startup time using two technologies. One is vLLM sleep and wake, which can entirely avoid model loading and CUDA graph compilation in applicable scenarios. The other is running multiple vLLM processes as children of a launcher process that has already done the Python module loading. FMA can manage multiple vLLM instances bound to one GPU, with one instance awake at a time, to accomplish fast switching of which model that GPU is used for; this generalizes to multiple GPUs of one node.
Together they turn model swap-in and replica scale-up from a minutes-scale cold start into a near-instant operation — without changing steady-state serving performance.

> [!NOTE]
> FMA's value is *actuation speed*, not inference throughput. Resident servers add only a small (~2.5%) CPU-memory overhead, and served performance matches a standard deployment. [Workload Autoscaling](../workload-autoscaling/README.md) decides *when* to scale; FMA addresses *how fast* the new capacity becomes ready. For **autoscaled** FMA, see the [Fast Model Actuation + KEDA guide](./fast-model-actuation-keda/README.md), where KEDA scales the requester pool on EPP flow-control metrics and each scale-up drives an FMA hot or warm start.

FMA uses the following **dual pod** technique to circumvent the exclusive, lifetime-long GPU allocation.

- **Server-requesting Pods** reserve GPU resources via the Kubernetes Pod scheduler and the kubelet — keeping cluster capacity accounting accurate — but do not run inference themselves.
- **Launcher Pods** (server-providing) run vLLM without requesting GPUs. They (a) gain access to all GPUs of their Node via special provisions that do not count this access as usage and (b) using `CUDA_VISIBLE_DEVICES`, as directed by the FMA controllers, get vLLM to use the specific GPU(s) reserved for the requesting pod.
- **FMA Controllers** manage the lifecycle: creating/deleting launchers, binding/unbinding requesting pods to launchers and vLLM instances in them, creating/deleting those vLLM instances, and orchestrating sleep/wake.

Server-requesting pods are managed through standard Kubernetes set objects and controllers such as Deployments and autoscalers. An FMA controller watches the server-requesting pods and translates scheduler decisions into actions on launcher pods and GPUs.

### Actuation paths

When a requesting pod is deleted, the controller puts the corresponding vLLM instance to sleep (model tensors move from GPU to main memory). Although the Kubernetes GPU allocation is released when the requesting pod is deleted, the vLLM instance retains the CUDA context in a small amount of GPU memory---until an FMA controller directs that launcher to delete that vLLM instance (which may happen, to limit memory usage). When capacity is needed again, the controller selects a launcher and takes the fastest available path:

- **Hot start** — if a new requesting pod arrives, serving the same model with the same command-line parameters and assigned to the same GPU, the controller wakes the sleeping instance by moving weights from CPU memory back to the GPU over PCIe; it resumes in seconds.
- **Warm start** — when there is no sleeping vLLM instance to wake but a launcher is available, the controller directs the launcher to create a new vLLM instance, taking advantage of the Python module loading the launcher has already done (tens of seconds).
- **Cold start (with launcher)** — create a new launcher pod, then initialize the instance; still faster than a no-FMA cold start, which additionally pays pod scheduling and image pull.

To bound memory, the controller keeps at most a configurable number of instances sleeping per accelerator, evicting the least-recently-used instances when that budget is exceeded.

> [!NOTE]
> Hot start (vLLM `/wake_up`) only occurs if the Kubernetes Pod scheduler assigns the new requesting pod to the same node (and GPU) where the sleeping vLLM instance resides. In a cluster with a single GPU per node, if the scheduler picks the same node, the GPU is necessarily the same one. In a multi-node pool the scheduler may assign the pod to a different node.

For more details see [the FMA repo README](https://github.com/llm-d-incubation/llm-d-fast-model-actuation/blob/main/README.md) and [the FMA repo docs](https://github.com/llm-d-incubation/llm-d-fast-model-actuation/tree/main/docs).

## Configuration

| Parameter               | Value                                                         |
| ----------------------- | ------------------------------------------------------------- |
| Model                   | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)  |
| Requesting pod replicas | 2                                                             |
| Launcher count          | 1 (per matching node)                                         |
| Placement               | Single node (`llm-d.ai/fma-node=true`, at least 2 GPUs)       |
| GPUs per requesting pod | 1                                                             |
| Router                  | None; clients call a requester pod's TCP proxy (port 8000)    |

## Prerequisites

This guide assumes you have a Kubernetes cluster with GPU nodes. It deploys no llm-d router: each requester pod serves inference through the FMA TCP proxy on port 8000, which forwards to the vLLM instance bound to it.

- Have the [proper client tools installed on your local system](../../helpers/client-setup/README.md) to use this guide.

- Checkout llm-d repo:

<!-- guide:prerequisites.clone start -->
<!-- llm-d-cicd:skip start -->
```bash
export BRANCH=main
git clone https://github.com/llm-d/llm-d.git && cd llm-d && git checkout ${BRANCH}
```
<!-- llm-d-cicd:skip end -->
<!-- guide:prerequisites.clone end -->

- Set the guide specific environment variables:

<!-- guide:env.static start -->
```bash
export REPO_ROOT=$(realpath $(git rev-parse --show-toplevel))
export GUIDE_NAME=fast-model-actuation
export NAMESPACE=llm-d-fast-model-actuation
export FMA_VERSION=0.9.0
export FMA_CHART_INSTANCE_NAME=fma
export MODEL=Qwen/Qwen3-0.6B
export INFRA_PROVIDER=ocp # options: ocp, gke
export FMA_NODE=
export CURL_TEST_IMAGE=cfmanteiga/alpine-bash-curl-jq:latest
export BENCHMARK_REF=main
export HARNESS=nop
export WORKLOAD=nop.yaml
export GATEWAY_CLASS=epponly # options: epponly, gke, agentgateway, istio
```
<!-- guide:env.static end -->

- Source the common guide environment variables:

<!-- guide:env.source start -->
```bash
source ${REPO_ROOT}/guides/env.sh
```
<!-- guide:env.source end -->

> [!NOTE]
> Some environment variables are common amongst guides. Inspect the file sourced above so the rest of the guide makes sense.

- Create a target namespace for the installation:

<!-- guide:prerequisites.namespace start -->
```bash
kubectl create namespace ${NAMESPACE} --dry-run=client -o yaml | kubectl apply -f -
```
<!-- guide:prerequisites.namespace end -->

## Installation Instructions

At minimum, the user running these commands needs rights to create and manage CRDs, ClusterRoles, ClusterRoleBindings, and Helm releases across namespaces.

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

The FMA controllers need cluster-level access to list nodes (for the launcher-populator), and the launcher pods run as a dedicated `fma-launcher` ServiceAccount with namespace-level access to get and patch their own pod (so the `state-change-reflector` sidecar can write the serving-state annotation). This applies the `fma-node-viewer` ClusterRole and the namespace-scoped `fma-launcher-pod-state-writer` Role/RoleBinding:

<!-- guide:deploy.rbac start -->
```bash
# ClusterRole (cluster-scoped): the FMA controllers list nodes for the launcher-populator
kubectl apply -f ${REPO_ROOT}/guides/${GUIDE_NAME}/rbac/clusterrole.yaml

# ServiceAccount + Role (namespaced): the launcher pods run as the
# fma-launcher ServiceAccount so the state-change-reflector sidecar can
# patch its own pod (the dual-pods.llm-d.ai/vllm-instance-signature
# annotation).
kubectl apply -n ${NAMESPACE} -f ${REPO_ROOT}/guides/${GUIDE_NAME}/rbac/role.yaml

# RoleBinding (namespaced): bind the Role to the fma-launcher ServiceAccount.
# Created imperatively (not from a static manifest) so ${NAMESPACE} drives both the
# binding's namespace and the subject ServiceAccount's namespace.
kubectl create rolebinding fma-launcher-pod-state-writer \
  --role=fma-launcher-pod-state-writer \
  --serviceaccount=${NAMESPACE}:fma-launcher \
  -n ${NAMESPACE} \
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

### 4. Select the FMA Node

Every requesting pod and launcher pod runs on one node. The platform overlay includes the [single-node component](./components/single-node/kustomization.yaml), which adds `llm-d.ai/fma-node: "true"` to the requester `Deployment`'s `nodeSelector` and to the `LauncherPopulationPolicy` node selector. The FMA controllers place each launcher on the node of the requester it serves, or on a node the `LauncherPopulationPolicy` matches, so no launcher lands elsewhere.

This step labels the node named by `FMA_NODE`, or, when `FMA_NODE` is empty, the first node with at least 2 allocatable `nvidia.com/gpu` (one per requester replica). The label is removed from every other node first:

<!-- guide:deploy.node start -->
```bash
if [ -z "${FMA_NODE}" ]; then
  FMA_NODE=$(kubectl get nodes \
    -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' \
    | awk '$2 >= 2 { print $1; exit }')
fi
echo "FMA node: ${FMA_NODE:?no node with at least 2 allocatable nvidia.com/gpu; set FMA_NODE}"
kubectl label nodes -l llm-d.ai/fma-node llm-d.ai/fma-node-
kubectl label node "${FMA_NODE}" llm-d.ai/fma-node=true --overwrite
```
<!-- guide:deploy.node end -->

### 5. Deploy the Model Server (Dual Pods)

Apply the FMA custom resources — `InferenceServerConfig`, `LauncherConfig`, and `LauncherPopulationPolicy` (which define the model to serve, the launcher pod template, and how many launchers to place) — **together with** the server-requesting pods that reserve GPUs and trigger model loading. The requester `Deployment` is included as a resource of `modelserver/kustomization.yaml` (via `../requester`), so a single apply stands up both halves of the dual-pods design. A `Deployment` is used for the requesters (rather than a bare `ReplicaSet`) so they integrate cleanly with autoscalers such as the Workload Variant Autoscaler (WVA).

The apply goes through the platform overlay selected by `INFRA_PROVIDER` (`platform/ocp` adds the single-node component to `modelserver/`; `platform/gke` also layers on the [GKE component](./components/gke/kustomization.yaml), see the note below):

<!-- guide:deploy.modelserver start -->
```bash
kubectl apply -n ${NAMESPACE} -k ${REPO_ROOT}/guides/${GUIDE_NAME}/platform/${INFRA_PROVIDER}

kubectl rollout status deployment/fma-requester -n ${NAMESPACE} --timeout=900s
```
<!-- guide:deploy.modelserver end -->

> [!NOTE]
> This guide uses [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) which is publicly accessible and does not require a HuggingFace token. For gated models, you would need to mount the token via a different mechanism (FMA's ISC does not support `secretKeyRef`).

> [!NOTE]
> `HF_HOME` points at `/tmp/hf_cache`, which is ephemeral node storage. This keeps the guide self-contained, but every fresh launcher re-downloads the model weights and re-runs `torch.compile`. For production — or any repeated benchmarking — back `HF_HOME` with a shared, persistent volume (a PVC, e.g. `ReadWriteMany`) so model weights and compiled graphs persist across launcher pods and are not recomputed on each start.

> [!NOTE]
> The launcher pod does **not** request GPU resources from the Kubernetes scheduler or device plugin. Instead, the FMA controller sets `CUDA_VISIBLE_DEVICES` to point to the GPU reserved by the corresponding requesting pod, giving the launcher direct access to that GPU via the CUDA runtime. The `runtimeClassName: nvidia` is required on platforms (e.g., OpenShift) where GPU driver libraries are injected via the runtime class rather than the device plugin resource request.

> [!NOTE]
> **GKE** (`INFRA_PROVIDER=gke`) has no `nvidia` RuntimeClass: the GKE device plugin only injects drivers and device nodes into containers that *request* `nvidia.com/gpu`. The `platform/gke` overlay therefore runs the launcher **privileged**, with the host driver tree (`/home/kubernetes/bin/nvidia`) and `/dev` bind-mounted — the same posture as GKE's own `nvidia-gpu-device-plugin` DaemonSet — and tolerates the `nvidia.com/gpu=present:NoSchedule` taint GKE puts on GPU nodes. Requires a GKE **Standard** cluster (Autopilot rejects privileged pods).

> [!NOTE]
> `launcherCount` is **per matching node**. Setting `launcherCount: 1` creates one launcher pod on each node that has `nvidia.com/gpu.present: "true"` (on GKE, `cloud.google.com/gke-gpu: "true"`, since GKE does not run GPU Feature Discovery) and `llm-d.ai/fma-node: "true"`, which is only the FMA node. Only launchers that get bound to a requesting pod will actually start a vLLM instance.

You should see:

- 2 requesting pods (`fma-requester-*`) in `Ready` state
- Launcher pods in `Running` state, all on the FMA node
- FMA controller pods

## Verification

### 1. Get the IP of a Requester Pod

Each requester pod runs the FMA TCP proxy on port 8000, forwarding to the vLLM instance bound to that requester. This takes the first requester pod; use `{.items[1].status.podIP}` for the second:

<!-- guide:verify.endpoint.standalone start -->
```bash
export IP=$(kubectl get pods -l app=fma-requester -n ${NAMESPACE} \
  -o jsonpath='{.items[0].status.podIP}')
echo "Requester pod IP: ${IP}"
```
<!-- guide:verify.endpoint.standalone end -->

### 2. Send a Test Request

Send a completion request to the requester pod's proxy from a temporary pod in the cluster:

<!-- guide:verify.tests.request start -->
```bash
kubectl run curl-test --rm -i --restart=Never \
  --image=${CURL_TEST_IMAGE} \
  --namespace="${NAMESPACE}" \
  --env="IP=${IP}" \
  --env="MODEL=${MODEL}" \
  -- /bin/sh -c 'curl -sS -X POST "http://${IP}:8000/v1/completions" -H "Content-Type: application/json" -d "{\"model\": \"${MODEL}\", \"prompt\": \"How are you today?\"}"'
```
<!-- guide:verify.tests.request end -->

### 3. Inspect the FMA Logs

The dual-pods controller logs how it binds each requester to a launcher, creates vLLM instances, and puts them to sleep or wakes them:

<!-- guide:verify.tests.logs start -->
```bash
kubectl logs deployment/${FMA_CHART_INSTANCE_NAME}-dual-pods-controller \
  -n ${NAMESPACE} --tail=200

for pod in $(kubectl get pods -l app.kubernetes.io/component=launcher \
    -n ${NAMESPACE} -o jsonpath='{.items[*].metadata.name}'); do
  echo "== ${pod} (node $(kubectl get pod ${pod} -n ${NAMESPACE} -o jsonpath='{.spec.nodeName}')) =="
  kubectl logs ${pod} -n ${NAMESPACE} -c inference-server --tail=200
  kubectl logs ${pod} -n ${NAMESPACE} -c state-change-reflector --tail=50
done

LAUNCHER_IPS=$(kubectl get pods -l app.kubernetes.io/component=launcher \
  -n ${NAMESPACE} -o jsonpath='{.items[*].status.podIP}')
kubectl run fma-vllm-logs --rm -i --restart=Never \
  --image=${CURL_TEST_IMAGE} \
  --namespace="${NAMESPACE}" \
  --env="LAUNCHER_IPS=${LAUNCHER_IPS}" \
  -- /bin/sh -c 'for ip in ${LAUNCHER_IPS}; do for id in $(curl -sS "http://${ip}:8001/v2/vllm/instances?detail=false" | jq -r ".instance_ids[]"); do echo "== launcher ${ip} instance ${id} =="; curl -sS -H "Range: bytes=-20000" "http://${ip}:8001/v2/vllm/instances/${id}/log"; echo; done; done'
```
<!-- guide:verify.tests.logs end -->

The second command prints, for each launcher pod, the launcher process (`inference-server` container) and the `state-change-reflector` sidecar, which mirrors serving state onto the pod. A launcher runs each vLLM instance as a child process, so vLLM's own output is not in the container log. The third command fetches it from the launcher API on port 8001 (`GET /v2/vllm/instances` lists instance IDs and `GET /v2/vllm/instances/{id}/log` returns the last 20 kB of that instance's log). Add `-f` to a `kubectl logs` command to follow it.

## Benchmarking

This guide uses [`llmdbenchmark`](https://github.com/llm-d/llm-d-benchmark) — the supported standard CLI for llm-d performance benchmarking. It defaults to the `nop` harness (which stands the stack up and validates it end-to-end without driving a synthetic load); the richer, FMA-specific experimentation workflow lives in [`llm-d-benchmark`](https://github.com/llm-d/llm-d-benchmark) itself.

> [!IMPORTANT]
> The Benchmarking section below contains only the **fast-model-actuation-specific commands** needed to drive the stack you just deployed — for everything else (and especially when something goes wrong), start at [`docs/operations/validation/benchmark.md`](../../docs/operations/validation/benchmark.md).

### 1. Install the CLI

<!-- guide:benchmark.setup start -->
```bash
curl -sSL https://raw.githubusercontent.com/llm-d/llm-d-benchmark/${BENCHMARK_REF}/install.sh | bash
cd llm-d-benchmark
source .venv/bin/activate
llmdbenchmark --version
```
<!-- guide:benchmark.setup end -->

> [!NOTE]
> Subsequent `llmdbenchmark` commands assume you are inside the `llm-d-benchmark` repo directory with the `venv` activated. If you open a new shell, re-run the commands above.

### 2. Resolve the endpoint of the stack you just deployed

<!-- guide:benchmark.endpoint.standalone start -->
```bash
export ENDPOINT_URL="http://$(kubectl get pods -l app=fma-requester -n ${NAMESPACE} -o jsonpath='{.items[0].status.podIP}'):8000"
```
<!-- guide:benchmark.endpoint.standalone end -->

### 3. Run the benchmark

<!-- guide:benchmark.execute start -->
```bash
llmdbenchmark \
  --spec           guides/${GUIDE_NAME} \
  run \
  --endpoint-url   "${ENDPOINT_URL}" \
  --gateway-class  "${GATEWAY_CLASS}" \
  --model          "${MODEL}" \
  --namespace      "${NAMESPACE}" \
  --harness        "${HARNESS}" \
  --workload       "${WORKLOAD}" \
  --analyze
```
<!-- guide:benchmark.execute end -->

## Cleanup

To remove all deployed components. **Order matters:** delete the model-server
CRs and the requester Deployment first, then wait for the requester and launcher
pods to drain while the dual-pods controller is still running to strip their
finalizers, and only then remove the controllers. Removing the controller before
the pods drain leaves finalizer-bound pods stuck in `Terminating` forever.

<!-- guide:cleanup start -->
```bash
kubectl delete -n ${NAMESPACE} -k ${REPO_ROOT}/guides/${GUIDE_NAME}/platform/${INFRA_PROVIDER} --ignore-not-found=true

kubectl wait --for=delete pod -l app=fma-requester -n ${NAMESPACE} --timeout=120s

kubectl wait --for=delete pod -l app.kubernetes.io/component=launcher -n ${NAMESPACE} --timeout=120s

helm uninstall ${FMA_CHART_INSTANCE_NAME} -n ${NAMESPACE}

kubectl label nodes -l llm-d.ai/fma-node llm-d.ai/fma-node-

kubectl delete -n ${NAMESPACE} -f ${REPO_ROOT}/guides/${GUIDE_NAME}/rbac/role.yaml --ignore-not-found=true

kubectl delete rolebinding fma-launcher-pod-state-writer -n ${NAMESPACE} --ignore-not-found=true
```
<!-- llm-d-cicd:skip start -->
```bash
kubectl delete -f ${REPO_ROOT}/guides/${GUIDE_NAME}/rbac/clusterrole.yaml --ignore-not-found=true

kubectl delete namespace ${NAMESPACE}

kubectl delete crd inferenceserverconfigs.fma.llm-d.ai launcherconfigs.fma.llm-d.ai launcherpopulationpolicies.fma.llm-d.ai
```
<!-- llm-d-cicd:skip end -->
<!-- guide:cleanup end -->

## Related

- [Fast Model Actuation + KEDA](./fast-model-actuation-keda/README.md): scale-from-zero autoscaling of FMA requesters on EPP flow-control metrics.
- [FMA repository](https://github.com/llm-d-incubation/llm-d-fast-model-actuation): controllers, CRDs and design docs.
