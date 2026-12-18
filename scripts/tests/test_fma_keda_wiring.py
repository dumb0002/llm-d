"""Render and wiring regression for the FMA + KEDA guide.

The guide serves two models behind one Gateway, in the fixed slots model-a and
model-b; MODEL_A and MODEL_B set the Hugging Face model each slot serves and are
rendered into modelserver/ and routing/ by envsubst. For each slot the same names
must line up across five layers, or requests reach the wrong pool, KEDA reads
the wrong queue, or the requester never binds to a vLLM instance:

  routing/       IPP baseModel == HTTPRoute header value, route -> pool name
  router/        Helm release (= InferencePool name) selects llm-d.ai/model
  modelserver/   requester Deployment carries that label and names its
                 InferenceServerConfig, whose --model is the IPP baseModel
  keda/          ScaledObject scales that requester on that pool's queue

The keda/ overlay also patches the upstream keda-epp queue ScaledObject by kind
only (its name is the envsubst placeholder ${SCALEDOBJECT_NAME}); a regression
there would leak ${...} placeholders into the render.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import guide  # noqa: E402

GUIDE_DIR = REPO_ROOT / "guides/fast-model-actuation/fast-model-actuation-keda"
DATA = yaml.safe_load((GUIDE_DIR / "guide.yaml").read_text())
NAMESPACE = DATA["env"]["static"]["NAMESPACE"]
MODELS = ["model-a", "model-b"]
# Slot -> the guide.yaml variable naming the Hugging Face model it serves.
MODEL_VARS = {"model-a": "MODEL_A", "model-b": "MODEL_B"}
DEFAULT_MODELS = {
    var: DATA["env"]["static"][var]["default"] for var in MODEL_VARS.values()
}


EMPTYDIR_CACHE = '[{"name":"model-cache","emptyDir":{}}]'


def _render(overlay: str, models: dict[str, str] = DEFAULT_MODELS) -> list[dict]:
    """Render an overlay as the guide applies it: kustomize, then envsubst of
    the given variables (by default MODEL_A and MODEL_B, with the emptyDir
    model cache)."""
    models = {
        "MODEL_CACHE_VOLUMES_JSON": EMPTYDIR_CACHE,
        "KEDA_MIN_REPLICAS": DATA["env"]["static"]["KEDA_MIN_REPLICAS"]["default"],
        "KEDA_MAX_REPLICAS": DATA["env"]["static"]["KEDA_MAX_REPLICAS"]["default"],
        "LAUNCHER_COUNT": DATA["env"]["static"]["LAUNCHER_COUNT"]["default"],
        "KEDA_RUNNING_TARGET_JSON": '"' + DATA["env"]["static"]["KEDA_RUNNING_TARGET"]["default"] + '"',
    } | models
    path = GUIDE_DIR / overlay
    if kubectl := shutil.which("kubectl"):
        cmd = [kubectl, "kustomize", str(path)]
    elif kustomize := shutil.which("kustomize"):
        cmd = [kustomize, "build", str(path)]
    else:
        pytest.skip("kubectl or kustomize is required for the render regression")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    rendered = result.stdout
    for var, value in models.items():
        rendered = rendered.replace(f"${{{var}}}", value)
    assert "${" not in rendered
    return [x for x in yaml.safe_load_all(rendered) if x]


def _named(docs: list[dict], kind: str) -> dict[str, dict]:
    return {x["metadata"]["name"]: x for x in docs if x["kind"] == kind}


def _emitted_calls(tmp_path: Path) -> list[str]:
    """Run the deploy and cleanup script CI emits, with kubectl/helm/git stubbed."""
    script = guide.emit_script(
        DATA, ["env", "deploy", "cleanup"], {"REPO_ROOT": str(REPO_ROOT)}, contexts={"ci"},
    )
    calls = tmp_path / "calls"
    stubs = (
        f'kubectl() {{ echo "kubectl $*" >> "{calls}"; }}\n'
        f'helm() {{ echo "helm $*" >> "{calls}"; }}\n'
        f'git() {{ case "$1" in rev-parse) command git "$@";; '
        f'*) echo "git $*" >> "{calls}";; esac; }}\n'
    )
    result = subprocess.run(
        ["bash", "-c", stubs + script], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return calls.read_text().splitlines()


def _router_releases(calls: list[str]) -> dict[str, list[str]]:
    """Router release name -> the values files it is installed with."""
    releases = {}
    for call in calls:
        if call.startswith("helm install ") and "llm-d-router-gateway" in call:
            argv = call.split()
            releases[argv[2]] = [argv[i + 1] for i, a in enumerate(argv) if a == "-f"]
    return releases


def _pool_selector(values_files: list[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for path in values_files:
        values = yaml.safe_load(Path(path).read_text()) or {}
        labels |= values.get("router", {}).get("modelServers", {}).get("matchLabels", {})
    return labels


def _pod_labels(deployment: dict) -> dict[str, str]:
    return deployment["spec"]["template"]["metadata"]["labels"]


def test_router_release_per_model_selects_only_its_requesters(tmp_path):
    releases = _router_releases(_emitted_calls(tmp_path))
    assert sorted(releases) == sorted(f"fma-keda-{m}" for m in MODELS)
    requesters = _named(_render("modelserver"), "Deployment")
    for model in MODELS:
        selector = _pool_selector(releases[f"fma-keda-{model}"])
        assert selector == {
            "llm-d.ai/guide": "fast-model-actuation-keda",
            "llm-d.ai/model": model,
        }
        for other in MODELS:
            matches = selector.items() <= _pod_labels(requesters[f"fma-requester-{other}"]).items()
            assert matches == (other == model), (model, other)


def test_requesters_name_their_model_config_and_share_one_launcher_config():
    docs = _render("modelserver")
    requesters = _named(docs, "Deployment")
    iscs = _named(docs, "InferenceServerConfig")
    launcher_configs = _named(docs, "LauncherConfig")
    assert sorted(requesters) == sorted(f"fma-requester-{m}" for m in MODELS)
    assert sorted(iscs) == sorted(f"fma-isc-{m}" for m in MODELS)
    assert list(launcher_configs) == ["fma-launcher"]
    assert launcher_configs["fma-launcher"]["spec"]["maxInstances"] >= len(MODELS)
    # One launcher per model on each node, so the populator never deletes the
    # launcher holding a model's sleeping instance.
    (lpp,) = _named(docs, "LauncherPopulationPolicy").values()
    assert lpp["spec"]["countForLauncher"] == [
        {"launcherConfigName": "fma-launcher", "launcherCount": len(MODELS)}
    ]
    for model in MODELS:
        dep = requesters[f"fma-requester-{model}"]
        assert dep["spec"]["replicas"] == 1
        # Disjoint selectors: the two Deployments share app: fma-requester.
        assert dep["spec"]["selector"]["matchLabels"] == {
            "app": "fma-requester",
            "llm-d.ai/model": model,
        }
        annotations = dep["spec"]["template"]["metadata"]["annotations"]
        assert annotations["dual-pods.llm-d.ai/inference-server-config"] == f"fma-isc-{model}"
        assert iscs[f"fma-isc-{model}"]["spec"]["launcherConfigName"] == "fma-launcher"


def test_routes_match_the_ipp_base_model_of_their_pools_model():
    routing = _render("routing")
    mappings = _named(routing, "ConfigMap")
    routes = _named(routing, "HTTPRoute")
    iscs = _named(_render("modelserver"), "InferenceServerConfig")
    for model in MODELS:
        options = iscs[f"fma-isc-{model}"]["spec"]["modelServerConfig"]["options"].split()
        served = options[options.index("--model") + 1]
        mapping = mappings[f"{model}-model-mapping"]
        assert mapping["metadata"]["labels"]["inference.llm-d.ai/ipp-managed"] == "true"
        assert mapping["data"]["baseModel"] == served
        route = routes[model]["spec"]
        assert route["parentRefs"][0]["name"] == "llm-d-inference-gateway"
        (rule,) = route["rules"]
        (match,) = rule["matches"]
        assert match["headers"] == [
            {"type": "Exact", "name": "X-Gateway-Base-Model-Name", "value": served}
        ]
        assert rule["backendRefs"] == [{
            "group": "inference.networking.k8s.io",
            "kind": "InferencePool",
            "name": f"fma-keda-{model}",
        }]


@pytest.mark.parametrize("overlay, variables", [
    ("modelserver", "${MODEL_A} ${MODEL_B} ${LAUNCHER_COUNT} ${MODEL_CACHE_VOLUMES_JSON}"),
    ("routing", "${MODEL_A} ${MODEL_B}"),
])
def test_overlays_are_applied_through_envsubst_of_the_model_variables(overlay, variables):
    script = guide.emit_script(DATA, ["deploy"], {"REPO_ROOT": str(REPO_ROOT)}, contexts={"ci"})
    expected = (
        f"kubectl kustomize ${{REPO_ROOT}}/guides/fast-model-actuation/${{GUIDE_NAME}}/{overlay} \\\n"
        f"  | envsubst '{variables}' \\\n"
        "  | kubectl apply -n ${NAMESPACE} -f -"
    )
    assert expected in script


def test_model_variables_reach_vllm_ipp_and_routes():
    models = {"MODEL_A": "example-org/model-one", "MODEL_B": "example-org/model-two"}
    iscs = _named(_render("modelserver", models), "InferenceServerConfig")
    routing = _render("routing", models)
    mappings = _named(routing, "ConfigMap")
    routes = _named(routing, "HTTPRoute")
    for slot, var in MODEL_VARS.items():
        options = iscs[f"fma-isc-{slot}"]["spec"]["modelServerConfig"]["options"].split()
        assert options[options.index("--model") + 1] == models[var]
        assert mappings[f"{slot}-model-mapping"]["data"]["baseModel"] == models[var]
        (rule,) = routes[slot]["spec"]["rules"]
        assert rule["matches"][0]["headers"][0]["value"] == models[var]


@pytest.mark.parametrize("min_replicas, max_replicas", [("0", "2"), ("1", "4")])
def test_scaledobjects_scale_each_requester_on_its_pools_queue(min_replicas, max_replicas):
    scaled = _named(
        _render("keda", {"KEDA_MIN_REPLICAS": min_replicas, "KEDA_MAX_REPLICAS": max_replicas}),
        "ScaledObject",
    )
    assert sorted(scaled) == sorted(f"fast-model-actuation-keda-{m}" for m in MODELS)
    for model in MODELS:
        obj = scaled[f"fast-model-actuation-keda-{model}"]
        # The guide applies with `kubectl apply -n ${NAMESPACE} -k`.
        assert "namespace" not in obj["metadata"]
        spec = obj["spec"]
        assert spec["scaleTargetRef"]["name"] == f"fma-requester-{model}"
        assert spec["minReplicaCount"] == int(min_replicas)
        assert spec["maxReplicaCount"] == int(max_replicas)
        assert spec["cooldownPeriod"] == 10
        # The scale-down window the guide's 240s scale-to-zero wait budgets for.
        behavior = spec["advanced"]["horizontalPodAutoscalerConfig"]["behavior"]
        assert behavior["scaleDown"]["stabilizationWindowSeconds"] == 10
        assert behavior["scaleUp"]["stabilizationWindowSeconds"] == 0
        (trigger,) = spec["triggers"]
        assert trigger["metadata"]["query"].strip() == (
            f'sum(llm_d_epp_flow_control_queue_size{{inference_pool="fma-keda-{model}"}})'
        )
        assert trigger["metadata"]["serverAddress"] == (
            "https://thanos-querier.openshift-monitoring.svc.cluster.local:9091"
        )
        assert trigger["metadata"]["authModes"] == "bearer"
        assert trigger["authenticationRef"] == {"name": "keda-prometheus-auth"}


def test_keda_auth_is_shared_and_namespace_free():
    docs = _render("keda")
    (auth,) = [x for x in docs if x["kind"] == "TriggerAuthentication"]
    assert auth["metadata"]["name"] == "keda-prometheus-auth"
    assert "namespace" not in auth["metadata"]
    # The guide's RBAC step creates a namespace-unique ClusterRoleBinding instead.
    assert not [x for x in docs if x["kind"] == "ClusterRoleBinding"]


def test_ipp_and_routers_target_the_istio_gateway(tmp_path):
    calls = _emitted_calls(tmp_path)
    version = DATA["env"]["static"]["IPP_VERSION"]["default"]
    (clone,) = [x for x in calls if x.startswith("git clone ")]
    assert f"--branch {version}" in clone
    (install,) = [x for x in calls if x.startswith("helm upgrade --install ipp ")]
    assert "--set provider.name=istio" in install
    assert "--set inferenceGateway.name=llm-d-inference-gateway" in install
    assert f"--set payloadProcessor.image.tag={version}" in install
    for release in _router_releases(calls):
        (call,) = [x for x in calls if x.startswith(f"helm install {release} ")]
        assert "--set provider.name=istio" in call
        # The chart's own catch-all HTTPRoute would conflict with routing/.
        assert "httpRoute.create" not in call


def test_waits_name_the_rendered_objects(tmp_path):
    calls = _emitted_calls(tmp_path)
    waited = {
        m.group(1) for x in calls
        if (m := re.search(r"--for=condition=Ready .*scaledobject/(\S+)", x))
    }
    assert waited == set(_named(_render("keda"), "ScaledObject"))
    rolled = {
        m.group(1) for x in calls
        if (m := re.search(r"rollout status deployment/(fma-requester\S*)", x))
    }
    assert rolled == set(_named(_render("modelserver"), "Deployment"))


def test_cleanup_drains_pods_before_removing_the_controllers(tmp_path):
    calls = _emitted_calls(tmp_path)
    order = [
        f"kubectl delete -n {NAMESPACE} -k {GUIDE_DIR / 'keda'} --ignore-not-found=true",
        f"kubectl delete -n {NAMESPACE} -k {GUIDE_DIR / 'modelserver'} --ignore-not-found=true",
        f"kubectl wait --for=delete pod -l app=fma-requester -n {NAMESPACE} --timeout=120s",
        f"kubectl wait --for=delete pod -l app.kubernetes.io/component=launcher"
        f" -n {NAMESPACE} --timeout=120s",
        f"helm uninstall fma -n {NAMESPACE}",
    ]
    positions = [calls.index(x) for x in order]
    assert positions == sorted(positions)


PLACEMENT_VARS = DEFAULT_MODELS | {
    "PLACEMENT_NODES_JSON": '["node-1","node-2"]',
    "PLACEMENT_TAINT_KEY": "nvidia.com/gpu",
    "PLACEMENT_TAINT_VALUE": "reserved",
}
HOSTNAME_MATCH = {"key": "kubernetes.io/hostname", "operator": "In", "values": ["node-1", "node-2"]}
TOLERATION = {"key": "nvidia.com/gpu", "operator": "Equal", "value": "reserved"}


@pytest.mark.parametrize("overlay", ["placement/nodes", "placement/taint"])
def test_placement_pins_launchers_and_requesters_to_the_listed_nodes(overlay):
    docs = _render(overlay, PLACEMENT_VARS)
    (lpp,) = _named(docs, "LauncherPopulationPolicy").values()
    selector = lpp["spec"]["enhancedNodeSelector"]["labelSelector"]
    assert selector["matchLabels"] == {"nvidia.com/gpu.present": "true"}
    assert selector["matchExpressions"] == [HOSTNAME_MATCH]
    requesters = _named(docs, "Deployment")
    assert sorted(requesters) == sorted(f"fma-requester-{m}" for m in MODELS)
    for dep in requesters.values():
        affinity = dep["spec"]["template"]["spec"]["affinity"]["nodeAffinity"]
        (term,) = affinity["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        assert term["matchExpressions"] == [HOSTNAME_MATCH]
    # Placement changes only where the pods run.
    base = _render("modelserver")
    assert sorted((x["kind"], x["metadata"]["name"]) for x in docs) == sorted(
        (x["kind"], x["metadata"]["name"]) for x in base
    )


@pytest.mark.parametrize("overlay, tolerated", [("placement/nodes", False), ("placement/taint", True)])
def test_only_taint_placement_tolerates_the_taint(overlay, tolerated):
    docs = _render(overlay, PLACEMENT_VARS)
    expected = [TOLERATION] if tolerated else None
    (launcher,) = _named(docs, "LauncherConfig").values()
    assert launcher["spec"]["podTemplate"]["spec"].get("tolerations") == expected
    for dep in _named(docs, "Deployment").values():
        assert dep["spec"]["template"]["spec"].get("tolerations") == expected


def _run_modelserver_step(tmp_path: Path, variables: dict[str, str], nodes: str) -> subprocess.CompletedProcess:
    """Run the emitted model_cache and modelserver steps with kubectl stubbed:
    `get nodes` prints ``nodes``, `get storageclass` prints a default class,
    `kustomize` runs for real, `apply` appends its input to applied.yaml."""
    kubectl = shutil.which("kubectl")
    if not kubectl:
        pytest.skip("kubectl is required to render the placement overlays")
    if not shutil.which("envsubst"):
        pytest.skip("envsubst is required to render the placement overlays")
    script = guide.emit_script(
        DATA, ["env", "deploy.model_cache", "deploy.modelserver"],
        {"REPO_ROOT": str(REPO_ROOT), **variables},
        contexts={"ci"},
    )
    stubs = (
        f'kubectl() {{ case "$1" in\n'
        f'  kustomize) "{kubectl}" "$@";;\n'
        f'  apply) {{ cat; echo "---"; }} >> "{tmp_path}/applied.yaml";;\n'
        f'  get) case "$2" in nodes) printf "{nodes}";; storageclass) printf default-sc;; esac;;\n'
        f'esac; }}\n'
    )
    return subprocess.run(["bash", "-c", stubs + script], capture_output=True, text=True, timeout=60)


def test_nodes_placement_applies_the_listed_nodes(tmp_path):
    result = _run_modelserver_step(
        tmp_path, {"PLACEMENT": "nodes", "PLACEMENT_NODES": "node-1, node-2"}, "",
    )
    assert result.returncode == 0, result.stderr
    docs = [x for x in yaml.safe_load_all((tmp_path / "applied.yaml").read_text()) if x]
    (lpp,) = _named(docs, "LauncherPopulationPolicy").values()
    assert lpp["spec"]["enhancedNodeSelector"]["labelSelector"]["matchExpressions"] == [HOSTNAME_MATCH]


def test_taint_placement_applies_the_tainted_nodes_and_toleration(tmp_path):
    result = _run_modelserver_step(
        tmp_path,
        {"PLACEMENT": "taint", "PLACEMENT_TAINT_KEY": "nvidia.com/gpu", "PLACEMENT_TAINT_VALUE": "reserved"},
        "node-1\\nnode-2\\n",
    )
    assert result.returncode == 0, result.stderr
    docs = [x for x in yaml.safe_load_all((tmp_path / "applied.yaml").read_text()) if x]
    (lpp,) = _named(docs, "LauncherPopulationPolicy").values()
    assert lpp["spec"]["enhancedNodeSelector"]["labelSelector"]["matchExpressions"] == [HOSTNAME_MATCH]
    (launcher,) = _named(docs, "LauncherConfig").values()
    assert launcher["spec"]["podTemplate"]["spec"]["tolerations"] == [TOLERATION]


@pytest.mark.parametrize("variables, nodes, message", [
    ({"PLACEMENT": "nodes"}, "", "PLACEMENT=nodes needs PLACEMENT_NODES"),
    ({"PLACEMENT": "taint"}, "", "PLACEMENT=taint needs PLACEMENT_TAINT_KEY"),
    ({"PLACEMENT": "taint", "PLACEMENT_TAINT_KEY": "x"}, "", "no GPU node is tainted x="),
])
def test_placement_without_nodes_fails_before_applying(tmp_path, variables, nodes, message):
    result = _run_modelserver_step(tmp_path, variables, nodes)
    assert result.returncode != 0
    assert message in result.stderr
    assert not (tmp_path / "applied.yaml").exists()


def _applied(tmp_path: Path) -> list[dict]:
    return [x for x in yaml.safe_load_all((tmp_path / "applied.yaml").read_text()) if x]


def _launcher_volumes(docs: list[dict]) -> list[dict]:
    (launcher,) = _named(docs, "LauncherConfig").values()
    spec = launcher["spec"]["podTemplate"]["spec"]
    (container,) = spec["containers"]
    env = {e["name"]: e["value"] for e in container["env"]}
    # HF_HOME and the compile cache sit on the mounted volume in every mode.
    assert container["volumeMounts"] == [{"name": "model-cache", "mountPath": "/model-cache"}]
    assert env["HF_HOME"] == "/model-cache/huggingface"
    assert env["VLLM_CACHE_ROOT"] == "/model-cache/vllm"
    return spec["volumes"]


def test_default_model_cache_is_an_emptydir_and_creates_no_claim(tmp_path):
    result = _run_modelserver_step(tmp_path, {}, "")
    assert result.returncode == 0, result.stderr
    docs = _applied(tmp_path)
    assert _launcher_volumes(docs) == [{"name": "model-cache", "emptyDir": {}}]
    assert not _named(docs, "PersistentVolumeClaim")


@pytest.mark.parametrize("storage_class, expected_class", [
    ("", "default-sc"),
    ("fast-rwx", "fast-rwx"),
])
def test_pvc_model_cache_creates_the_claim_the_launchers_mount(tmp_path, storage_class, expected_class):
    result = _run_modelserver_step(
        tmp_path,
        {"MODEL_CACHE": "pvc", "MODEL_CACHE_STORAGE_CLASS": storage_class,
         "PLACEMENT": "nodes", "PLACEMENT_NODES": "node-1,node-2"},
        "",
    )
    assert result.returncode == 0, result.stderr
    docs = _applied(tmp_path)
    (claim,) = _named(docs, "PersistentVolumeClaim").values()
    static = DATA["env"]["static"]
    assert claim["metadata"]["name"] == static["MODEL_CACHE_PVC"]["default"]
    assert claim["spec"] == {
        "accessModes": ["ReadWriteMany"],
        "storageClassName": expected_class,
        "resources": {"requests": {"storage": static["MODEL_CACHE_SIZE"]["default"]}},
    }
    assert _launcher_volumes(docs) == [
        {"name": "model-cache", "persistentVolumeClaim": {"claimName": claim["metadata"]["name"]}}
    ]
    # The cache composes with placement.
    (lpp,) = _named(docs, "LauncherPopulationPolicy").values()
    assert lpp["spec"]["enhancedNodeSelector"]["labelSelector"]["matchExpressions"] == [HOSTNAME_MATCH]


def test_cleanup_keeps_the_model_cache_claim():
    script = guide.emit_script(DATA, ["cleanup"], {"REPO_ROOT": str(REPO_ROOT)}, contexts={"ci"})
    assert "pvc" not in script.lower()


@pytest.mark.parametrize("min_replicas, waits_for_zero", [("0", True), ("1", False)])
def test_keda_step_waits_for_zero_only_when_scaling_from_zero(min_replicas, waits_for_zero):
    script = guide.emit_script(
        DATA, ["env", "deploy.keda"],
        {"REPO_ROOT": str(REPO_ROOT), "KEDA_MIN_REPLICAS": min_replicas, "KEDA_METRIC": "queue"},
        contexts={"ci"},
    )
    assert ("--for=jsonpath='{.spec.replicas}'=0" in script) == waits_for_zero
    assert "| envsubst '${KEDA_MIN_REPLICAS} ${KEDA_MAX_REPLICAS}' \\\n" in script


def test_keda_replica_bounds_default_to_one_and_two():
    static = DATA["env"]["static"]
    assert static["KEDA_MIN_REPLICAS"]["default"] == "1"
    assert static["KEDA_MAX_REPLICAS"]["default"] == "2"


@pytest.mark.parametrize("min_replicas, max_replicas, ok", [
    ("1", "1", True), ("0", "3", True), ("1", "0", False), ("0", "0", False),
])
def test_keda_step_rejects_a_ceiling_below_the_floor(tmp_path, min_replicas, max_replicas, ok):
    script = guide.emit_script(
        DATA, ["env", "deploy.keda"],
        {"REPO_ROOT": str(REPO_ROOT), "KEDA_MIN_REPLICAS": min_replicas, "KEDA_MAX_REPLICAS": max_replicas},
        contexts={"ci"},
    )
    stubs = 'kubectl() { :; }\n'
    result = subprocess.run(["bash", "-c", stubs + script], capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == ok, result.stderr
    if not ok:
        assert "KEDA_MAX_REPLICAS must be at least 1" in result.stderr


@pytest.mark.parametrize("count", ["2", "7"])
def test_launcher_count_sets_launchers_per_node(count):
    (lpp,) = _named(_render("modelserver", DEFAULT_MODELS | {"LAUNCHER_COUNT": count}), "LauncherPopulationPolicy").values()
    assert lpp["spec"]["countForLauncher"][0]["launcherCount"] == int(count)


@pytest.mark.parametrize("count, ok", [("2", True), ("7", True), ("0", False), ("x", False)])
def test_modelserver_step_rejects_a_bad_launcher_count(tmp_path, count, ok):
    script = guide.emit_script(
        DATA, ["env", "deploy.modelserver"], {"REPO_ROOT": str(REPO_ROOT), "LAUNCHER_COUNT": count},
        contexts={"ci"},
    )
    stubs = 'kubectl() { :; }\nenvsubst() { :; }\n'
    result = subprocess.run(["bash", "-c", stubs + script], capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == ok, result.stderr
    if not ok:
        assert "LAUNCHER_COUNT must be a positive integer" in result.stderr


def test_running_metric_scales_each_requester_on_its_models_in_flight_requests():
    models = {"MODEL_A": "example-org/model-one", "MODEL_B": "example-org/model-two",
              "KEDA_RUNNING_TARGET_JSON": '"5"', "NAMESPACE": "example-ns"}
    queue = _named(_render("keda"), "ScaledObject")
    scaled = _named(_render("keda-running", models), "ScaledObject")
    assert sorted(scaled) == sorted(queue)
    for slot, var in MODEL_VARS.items():
        name = f"fast-model-actuation-keda-{slot}"
        (trigger,) = scaled[name]["spec"]["triggers"]
        selector = f'namespace="example-ns", model_name="{models[var]}"'
        assert trigger["metadata"]["query"].split() == (
            f"(sum(llm_d_epp_request_running{{{selector}}}) or vector(0))"
            f" + (sum(llm_d_epp_flow_control_queue_size{{{selector}}}) or vector(0))"
        ).split()
        assert trigger["metadata"]["threshold"] == "5"
        assert trigger["metricType"] == "AverageValue"
        # Everything else (target, bounds, auth) matches the queue ScaledObject.
        assert {k: v for k, v in scaled[name]["spec"].items() if k != "triggers"} == {
            k: v for k, v in queue[name]["spec"].items() if k != "triggers"
        }
        (queue_trigger,) = queue[name]["spec"]["triggers"]
        assert trigger["authenticationRef"] == queue_trigger["authenticationRef"]
        assert trigger["metadata"]["serverAddress"] == queue_trigger["metadata"]["serverAddress"]


@pytest.mark.parametrize("metric, overlay", [("queue", "keda"), ("running", "keda-running")])
def test_keda_step_applies_the_overlay_for_its_metric(metric, overlay):
    script = guide.emit_script(
        DATA, ["env", "deploy.keda"], {"REPO_ROOT": str(REPO_ROOT), "KEDA_METRIC": metric},
        contexts={"ci"},
    )
    applied = re.findall(r"\$\{GUIDE_NAME\}/(keda[\w-]*) \\", script)
    assert applied == [overlay]


@pytest.mark.parametrize("target, ok", [("8", True), ("0", False), ("x", False)])
def test_keda_step_rejects_a_bad_running_target(target, ok):
    script = guide.emit_script(
        DATA, ["env", "deploy.keda"],
        {"REPO_ROOT": str(REPO_ROOT), "KEDA_METRIC": "running", "KEDA_RUNNING_TARGET": target},
        contexts={"ci"},
    )
    stubs = 'kubectl() { :; }\nenvsubst() { :; }\n'
    result = subprocess.run(["bash", "-c", stubs + script], capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == ok, result.stderr


def test_keda_metric_defaults_to_running_requests():
    assert DATA["env"]["static"]["KEDA_METRIC"]["default"] == "running"


def _run_phases(tmp_path: Path, env: dict[str, str]) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run demo/phases.sh with kubectl stubbed; return the result and the log of
    phase markers and inference-perf Job applies/deletes."""
    if not shutil.which("envsubst"):
        pytest.skip("envsubst is required to render the inference-perf Job")
    log = tmp_path / "log"
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "kubectl").write_text(f"""#!/usr/bin/env bash
case "$1" in
  apply) awk '/^kind: Job/ {{j=1}} j && /^  name:/ {{print "apply " $2; exit}}' >> {log} ;;
  delete) [ "$2" = pods ] && echo "delete-launchers" >> {log} || echo "delete $3" >> {log} ;;
  get) case "$*" in
         *"-o name"*) printf 'pod/launcher-1\\npod/launcher-2\\n' ;;
         *jsonpath*) printf 'True\\nTrue\\n' ;;
       esac ;;
  wait) echo "wait $3" >> {log} ;;
esac
""")
    (stub / "sleep").write_text("#!/bin/sh\n")
    for f in stub.iterdir():
        f.chmod(0o755)
    envsubst_dir = Path(shutil.which("envsubst")).parent
    base = {"PATH": f"{stub}:{envsubst_dir}:/usr/bin:/bin", "NAMESPACE": "ns", "GATEWAY_HOST": "gw",
            "MODEL_A": "org/a", "MODEL_B": "org/b"}
    with log.open("a") as out:  # phase markers interleave with the stub's log
        result = subprocess.run(
            ["bash", str(GUIDE_DIR / "demo" / "phases.sh")], env=base | env,
            stdout=out, stderr=subprocess.PIPE, text=True, timeout=60,
        )
    return result, log.read_text().splitlines()


def test_demo_phases_run_one_job_per_wanted_replica(tmp_path):
    result, log = _run_phases(tmp_path, {})
    assert result.returncode == 0, result.stderr
    # Both models reach zero, then the launchers are replaced, before any load.
    first_apply = next(i for i, x in enumerate(log) if x.startswith("apply "))
    assert log.index("delete-launchers") < first_apply
    waits = [x for x in log[:log.index("delete-launchers")] if x.startswith("wait ")]
    assert waits == [f"wait deployment/fma-requester-{m}" for m in MODELS]
    # Replay the log: live Jobs per model at the end of each phase.
    live: set[str] = set()
    per_phase = []
    for line in log + ["== end"]:
        if line.startswith(("== phase", "== done", "== end")):
            per_phase.append({m: sum(j.startswith(f"inference-perf-{m}-") for j in live) for m in MODELS})
        elif line.startswith("apply "):
            live.add(line.split()[1])
        elif line.startswith("delete "):
            live.discard(line.split()[1])
    # Before phase 1, after phases 1-3, then after the final teardown.
    assert per_phase[1:] == [
        {"model-a": 7, "model-b": 0},
        {"model-a": 2, "model-b": 5},
        {"model-a": 5, "model-b": 2},
        {"model-a": 0, "model-b": 0},
    ]
    # Phase 3: model-b shrinks before model-a grows.
    phase3 = log[log.index(next(x for x in log if x.startswith("== phase 3"))):]
    first_b_delete = next(i for i, x in enumerate(phase3) if x == "delete inference-perf-model-b-3")
    first_a_grow = next(i for i, x in enumerate(phase3) if x == "apply inference-perf-model-a-3")
    assert first_b_delete < first_a_grow


def test_demo_phases_rejects_mismatched_phase_lists(tmp_path):
    result, _ = _run_phases(tmp_path, {"A_PHASES": "7 2", "B_PHASES": "0 5 2"})
    assert result.returncode != 0
    assert "same length" in result.stderr


def test_grafana_reads_only_this_namespace_and_loads_repo_dashboards():
    # ${token} stays for the Grafana Operator; substituted here only so the
    # render check (no leftover placeholders) applies to everything else.
    docs = _render("observability", {"NAMESPACE": "example-ns", "token": "TOKEN"})
    (grafana,) = _named(docs, "Grafana").values()
    selector = grafana["metadata"]["labels"]
    (source,) = _named(docs, "GrafanaDatasource").values()
    assert source["spec"]["instanceSelector"]["matchLabels"].items() <= selector.items()
    ds = source["spec"]["datasource"]
    assert ds["url"] == "https://thanos-querier.openshift-monitoring.svc.cluster.local:9092"
    assert ds["jsonData"]["customQueryParameters"] == "namespace=example-ns"
    assert ds["jsonData"]["httpMethod"] == "GET"  # the tenancy port rejects POST
    # The operator fills ${token} from the token Secret of a view-only account.
    assert ds["secureJsonData"]["httpHeaderValue1"] == "Bearer TOKEN"
    (ref,) = source["spec"]["valuesFrom"]
    secret = _named(docs, "Secret")[ref["valueFrom"]["secretKeyRef"]["name"]]
    account = secret["metadata"]["annotations"]["kubernetes.io/service-account.name"]
    (binding,) = _named(docs, "RoleBinding").values()
    assert binding["roleRef"]["name"] == "view"
    assert binding["subjects"] == [{"kind": "ServiceAccount", "name": account, "namespace": "example-ns"}]
    dashboards = _named(docs, "GrafanaDashboard")
    assert dashboards
    repo_dashboards = REPO_ROOT / "guides" / "recipes" / "observability" / "grafana" / "dashboards"
    for dash in dashboards.values():
        spec = dash["spec"]
        assert spec["instanceSelector"]["matchLabels"].items() <= selector.items()
        assert (repo_dashboards / spec["configMapRef"]["key"]).is_file()
        assert spec["datasources"] == [{"inputName": "DS_PROMETHEUS", "datasourceName": ds["name"]}]
