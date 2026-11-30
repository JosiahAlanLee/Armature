#!/usr/bin/env python3
"""Self-test for verify_wave5_suite.py (standard library only).

Builds a tiny two-joint skinned, animated GLB in memory and checks that the harness
accepts it, rejects a broken copy (weights that do not sum to one, a wrong inverse bind
matrix), rejects an empty artifacts directory, and carries the same static GLB baseline
as wave5_contracts_expected.json.

    python3 tools/wave5/selftest_verify.py
"""

from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_wave5_suite as v  # noqa: E402


def make_glb(path: pathlib.Path, weight_sum: float = 1.0, ibm_shift: float = 0.0) -> None:
    blob = bytearray()
    views, accessors = [], []

    def add(data: bytes, comp: int, count: int, typ: str) -> int:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        accessors.append({"bufferView": len(views) - 1, "componentType": comp, "count": count, "type": typ})
        return len(accessors) - 1

    pos = add(struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0), 5126, 3, "VEC3")
    joints = add(struct.pack("<12B", 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0), 5121, 3, "VEC4")
    w = weight_sum
    weights = add(struct.pack("<12f", 0.5 * w, 0.5 * w, 0, 0, 0.25 * w, 0.75 * w, 0, 0, w, 0, 0, 0), 5126, 3, "VEC4")
    # joint 0 at the origin, joint 1 a child translated (0, 2, 0): inverse binds are pure translations
    ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    ibm1 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -2.0 + ibm_shift, 0, 1]
    ibm = add(struct.pack("<32f", *ident, *ibm1), 5126, 2, "MAT4")
    times = add(struct.pack("<3f", 0.0, 0.5, 1.0), 5126, 3, "SCALAR")
    rots = add(struct.pack("<12f", 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1), 5126, 3, "VEC4")
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": accessors,
        "nodes": [
            {"name": "root", "children": [1]},
            {"name": "tip", "translation": [0, 2, 0]},
            {"name": "mesh", "mesh": 0, "skin": 0},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": weights}}]}],
        "skins": [{"joints": [0, 1], "inverseBindMatrices": ibm}],
        "animations": [{
            "name": "TEST",
            "samplers": [{"input": times, "output": rots, "interpolation": "LINEAR"}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
        }],
        "scenes": [{"nodes": [0, 2]}],
        "scene": 0,
    }
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    total = 12 + 8 + len(js) + 8 + len(blob)
    path.write_bytes(
        struct.pack("<III", v.GLTF_MAGIC, 2, total)
        + struct.pack("<II", len(js), 0x4E4F534A) + js
        + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    )


def expect_fail(label: str, fn) -> None:
    try:
        fn()
    except v.CheckFailure as exc:
        print(f"[PASS] rejected {label}: {exc}")
        return
    raise SystemExit(f"[FAIL] harness accepted {label}")


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d)
        good = root / "good"
        good.mkdir()
        make_glb(good / "two_joint.glb")
        v.verify_sidecars_and_reports(good)

        make_glb(root / "bad_weights.glb", weight_sum=0.9)
        expect_fail("weights summing to 0.9", lambda: v.verify_animated_glb(root / "bad_weights.glb"))
        make_glb(root / "bad_ibm.glb", ibm_shift=0.01)
        expect_fail("inverse bind matrix off by 0.01 u", lambda: v.verify_animated_glb(root / "bad_ibm.glb"))

        empty = root / "empty"
        empty.mkdir()
        expect_fail("an empty artifacts directory", lambda: v.verify_sidecars_and_reports(empty))

    manifest = json.loads((HERE / "wave5_contracts_expected.json").read_text(encoding="utf-8"))
    base = {k: (e["bytes"], e["sha256"]) for k, e in manifest["static_glb_baseline_linux_x86_64"].items()}
    if base != v.EXPECTED_STATIC_GLBS:
        raise SystemExit("[FAIL] static GLB baseline differs between the harness and the manifest")
    print("[PASS] static GLB baseline matches wave5_contracts_expected.json")
    print("[HARNESS SELF-TEST PASSED]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
