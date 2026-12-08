"""Render regression for the Fast Model Actuation guides' platform overlays.

platform/<INFRA_PROVIDER> is what the guides apply. Apart from the base
guide's single-node component, `ocp` must be a passthrough of modelserver/ and
`gke` must carry exactly the GKE component's adaptations: no nvidia RuntimeClass,
a privileged launcher with the host driver tree and /dev mounted, the GPU taint
toleration, and the GKE GPU node label on the LauncherPopulationPolicy. Both FMA
guides compose the same GKE component and are covered here.

The base guide's overlays also compose components/single-node, which adds the
`llm-d.ai/fma-node: "true"` label to the requester Deployment's nodeSelector and
to the LauncherPopulationPolicy's node selector, on both providers.
"""

from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

FMA_DIR = Path(__file__).resolve().parents[2] / "guides/fast-model-actuation"
GUIDES = {
    "fma": FMA_DIR,
    "fma-keda": FMA_DIR / "fast-model-actuation-keda",
}
# Guides whose platform overlays compose components/single-node.
SINGLE_NODE_GUIDES = {"fma"}
SINGLE_NODE_LABEL = "llm-d.ai/fma-node"


def _render(path: Path) -> list[dict]:
    if kubectl := shutil.which("kubectl"):
        cmd = [kubectl, "kustomize", str(path)]
    elif kustomize := shutil.which("kustomize"):
        cmd = [kustomize, "build", str(path)]
    else:
        pytest.skip("kubectl or kustomize is required for the render regression")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return [x for x in yaml.safe_load_all(result.stdout) if x]


def _by_kind(docs: list[dict], kind: str) -> dict:
    return next(x for x in docs if x.get("kind") == kind)


def _render_platform(guide: str, provider: str) -> list[dict]:
    """Render platform/<provider> with the single-node additions stripped, so
    the remaining objects can be compared with the passthrough/GKE invariants."""
    docs = _render(GUIDES[guide] / "platform" / provider)
    if guide not in SINGLE_NODE_GUIDES:
        return docs
    requester = _by_kind(docs, "Deployment")["spec"]["template"]["spec"]
    assert requester.pop("nodeSelector") == {SINGLE_NODE_LABEL: "true"}
    match = _by_kind(docs, "LauncherPopulationPolicy")["spec"][
        "enhancedNodeSelector"]["labelSelector"]["matchLabels"]
    assert match.pop(SINGLE_NODE_LABEL) == "true"
    return docs


@pytest.mark.parametrize("guide", sorted(GUIDES))
def test_ocp_platform_is_a_passthrough(guide):
    base = GUIDES[guide]
    assert _render_platform(guide, "ocp") == _render(base / "modelserver")


@pytest.mark.parametrize("guide", sorted(GUIDES))
def test_gke_platform_adapts_launcher_and_lpp(guide):
    docs = _render_platform(guide, "gke")
    assert sorted(x["kind"] for x in docs) == sorted(
        x["kind"] for x in _render(GUIDES[guide] / "modelserver")
    )

    pod = _by_kind(docs, "LauncherConfig")["spec"]["podTemplate"]["spec"]
    assert "runtimeClassName" not in pod
    assert {"key": "nvidia.com/gpu", "operator": "Equal", "value": "present",
            "effect": "NoSchedule"} in pod["tolerations"]
    volumes = {v["name"]: v["hostPath"]["path"] for v in pod["volumes"]}
    assert volumes == {"nvidia-driver": "/home/kubernetes/bin/nvidia", "dev": "/dev"}
    launcher = pod["containers"][0]
    assert launcher["securityContext"] == {"privileged": True}
    mounts = {m["name"]: m["mountPath"] for m in launcher["volumeMounts"]}
    assert mounts == {"nvidia-driver": "/usr/local/nvidia", "dev": "/dev"}

    lpp = _by_kind(docs, "LauncherPopulationPolicy")["spec"]
    assert lpp["enhancedNodeSelector"]["labelSelector"]["matchLabels"] == {
        "cloud.google.com/gke-gpu": "true"
    }


@pytest.mark.parametrize("guide", sorted(GUIDES))
def test_gke_platform_leaves_every_other_object_untouched(guide):
    patched = {"LauncherConfig", "LauncherPopulationPolicy"}

    def others(docs: list[dict]) -> list[dict]:
        return [x for x in docs if x["kind"] not in patched]

    assert others(_render_platform(guide, "gke")) == others(
        _render(GUIDES[guide] / "modelserver")
    )


@pytest.mark.parametrize("provider", ["ocp", "gke"])
def test_single_node_component_pins_requester_and_lpp(provider):
    """The base guide confines requesters, and through them and the LPP every
    launcher, to the node labelled llm-d.ai/fma-node=true."""
    docs = _render(GUIDES["fma"] / "platform" / provider)
    requester = _by_kind(docs, "Deployment")["spec"]["template"]["spec"]
    assert requester["nodeSelector"] == {SINGLE_NODE_LABEL: "true"}
    match = _by_kind(docs, "LauncherPopulationPolicy")["spec"][
        "enhancedNodeSelector"]["labelSelector"]["matchLabels"]
    assert match[SINGLE_NODE_LABEL] == "true"
    gpu_label = {"ocp": "nvidia.com/gpu.present", "gke": "cloud.google.com/gke-gpu"}
    assert match[gpu_label[provider]] == "true"


@pytest.mark.parametrize("guide", sorted(GUIDES))
@pytest.mark.parametrize("provider", ["base", "ocp", "gke"])
def test_model_detection_overlay_matches_served_model(guide, provider):
    """llm-d-benchmark renders modelserver/gpu/vllm/<INFRA_PROVIDER> to detect
    the served model; every provider must resolve and name the guide's model."""
    docs = _render(GUIDES[guide] / "modelserver/gpu/vllm" / provider)
    assert len(docs) == 1 and docs[0]["kind"] == "Deployment"
    assert docs[0]["spec"]["replicas"] == 0
    (model,) = docs[0]["spec"]["template"]["spec"]["containers"][0]["args"]
    isc = _by_kind(_render(GUIDES[guide] / "modelserver"), "InferenceServerConfig")
    options = isc["spec"]["modelServerConfig"]["options"].split()
    assert options[options.index("--model") + 1] == model
