#!/usr/bin/env python3
"""
Standalone zero-dependency Wave 5 verification harness for JosiahAlanLee/Armature.

Usage:
  1) Validate an existing Wave 5 output directory & animated GLB(s):
       python3 verify_wave5_suite.py --artifacts-dir /path/to/wave5_out

  2) Run the full build + CLI + determinism + static-SHA256 + GLB binary audit:
       python3 verify_wave5_suite.py --repo /path/to/Armature --run-cli
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import platform
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
GLTF_MAGIC = 0x46546C67

EXPECTED_JOINTS = ["root", "spine", "chest", "neck", "head", "neck_lame_lower"]
EXPECTED_CLIPS = {
    "IDLE": (48, True),
    "LOOK_LEFT": (24, False),
    "LOOK_RIGHT": (24, False),
    "LOOK_RETURN": (24, False),
    "GUARD": (36, False),
    "CAST_PREP": (48, False),
}
EXPECTED_STATIC_GLBS = {
    "cuirass_game": (159168, "741c612773c5882a0f1c50f82330ce4726ac3f37362ffa13cb9d3aa23b8c481d"),
    "cuirass_master": (725032, "9a1f0f60d8cc7c0a2bfaca07f6c40959695f6e3f2c985738e1a7ab22d678dd66"),
    "helmet_game": (173376, "4f6b4ba4082b6b5961c0d1817b197dc5644560a7357dee22b64e1ba73387a9de"),
    "helmet_master": (830148, "1bfe97ab7eb562b5ac3112eb1cb15bfbc63a5d031f2da5daf79afbc3fc34ac68"),
}


class CheckFailure(RuntimeError):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailure(msg)


def sha256_hex(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_glb(path: pathlib.Path) -> Tuple[Dict[str, Any], bytes]:
    raw = path.read_bytes()
    require(len(raw) >= 20, f"{path}: GLB too small ({len(raw)} bytes)")
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    require(magic == GLTF_MAGIC, f"{path}: bad GLB magic 0x{magic:08x}")
    require(version == 2, f"{path}: expected GLB version 2, got {version}")
    require(total_len == len(raw), f"{path}: header length {total_len} != file size {len(raw)}")

    offset = 12
    json_doc: Dict[str, Any] | None = None
    bin_blob = b""
    while offset < len(raw):
        require(offset % 4 == 0, f"{path}: unaligned GLB chunk at offset {offset}")
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:
            json_doc = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_blob = chunk_data

    require(json_doc is not None, f"{path}: missing JSON chunk")
    return json_doc, bin_blob


def read_accessor_floats(gltf: Dict[str, Any], bin_blob: bytes, acc_idx: int, comp_count: int) -> List[Tuple[float, ...]]:
    acc = gltf["accessors"][acc_idx]
    require(acc["componentType"] == 5126, f"accessor {acc_idx}: expected FLOAT (5126), got {acc['componentType']}")
    bv = gltf["bufferViews"][acc["bufferView"]]
    base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    stride = bv.get("byteStride", comp_count * 4)
    fmt = "<" + ("f" * comp_count)
    return [struct.unpack_from(fmt, bin_blob, base + i * stride) for i in range(count)]


def read_accessor_joints4(gltf: Dict[str, Any], bin_blob: bytes, acc_idx: int) -> List[Tuple[int, int, int, int]]:
    acc = gltf["accessors"][acc_idx]
    ctype = acc["componentType"]
    require(ctype in (5121, 5123), f"JOINTS_0 accessor {acc_idx}: expected UNSIGNED_BYTE (5121) or UNSIGNED_SHORT (5123), got {ctype}")
    bv = gltf["bufferViews"][acc["bufferView"]]
    base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    elem_bytes = 4 if ctype == 5121 else 8
    fmt = "<BBBB" if ctype == 5121 else "<HHHH"
    stride = bv.get("byteStride", elem_bytes)
    return [struct.unpack_from(fmt, bin_blob, base + i * stride) for i in range(count)]


def mat4_mul(a: Tuple[float, ...], b: Tuple[float, ...]) -> List[float]:
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = (
                a[0 * 4 + r] * b[c * 4 + 0]
                + a[1 * 4 + r] * b[c * 4 + 1]
                + a[2 * 4 + r] * b[c * 4 + 2]
                + a[3 * 4 + r] * b[c * 4 + 3]
            )
    return out


def node_local_mat4(node: Dict[str, Any]) -> Tuple[float, ...]:
    if "matrix" in node:
        return tuple(float(x) for x in node["matrix"])
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return (
        (1.0 - 2.0 * (yy + zz)) * sx, 2.0 * (xy + wz) * sx, 2.0 * (xz - wy) * sx, 0.0,
        2.0 * (xy - wz) * sy, (1.0 - 2.0 * (xx + zz)) * sy, 2.0 * (yz + wx) * sy, 0.0,
        2.0 * (xz + wy) * sz, 2.0 * (yz - wx) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        float(tx), float(ty), float(tz), 1.0,
    )


def verify_animated_glb(path: pathlib.Path, expect_textured: bool = False, expected_joint_count: int | None = None) -> None:
    gltf, bin_blob = parse_glb(path)
    skins = gltf.get("skins", [])
    require(len(skins) >= 1, f"{path}: missing skins[]")
    skin = skins[0]
    joint_nodes = skin["joints"]
    if expected_joint_count is not None:
        require(
            len(joint_nodes) == expected_joint_count,
            f"{path}: expected {expected_joint_count} skin joints, got {len(joint_nodes)}",
        )
    require(len(joint_nodes) <= 128, f"{path}: exceeds 128-joint budget ({len(joint_nodes)})")

    nodes = gltf["nodes"]
    parent_map: Dict[int, int] = {}
    for idx, n in enumerate(nodes):
        for ch in n.get("children", []):
            parent_map[ch] = idx

    def world_mat(n_idx: int) -> Tuple[float, ...]:
        m = node_local_mat4(nodes[n_idx])
        if n_idx in parent_map:
            return tuple(mat4_mul(world_mat(parent_map[n_idx]), m))
        return m

    ibms = read_accessor_floats(gltf, bin_blob, skin["inverseBindMatrices"], 16)
    require(len(ibms) == len(joint_nodes), f"{path}: IBM count {len(ibms)} != joint count {len(joint_nodes)}")
    ident = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    for j_slot, node_idx in enumerate(joint_nodes):
        prod = mat4_mul(world_mat(node_idx), ibms[j_slot])
        err = max(abs(prod[k] - ident[k]) for k in range(16))
        require(err <= 1e-4, f"{path}: joint slot {j_slot} (node {node_idx}) W_bind * IBM error {err:.6e} > 1e-4")

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim["attributes"]
            require("JOINTS_0" in attrs and "WEIGHTS_0" in attrs, f"{path}: primitive missing JOINTS_0/WEIGHTS_0")
            joints4 = read_accessor_joints4(gltf, bin_blob, attrs["JOINTS_0"])
            weights = read_accessor_floats(gltf, bin_blob, attrs["WEIGHTS_0"], 4)
            require(len(joints4) == len(weights), f"{path}: JOINTS_0/WEIGHTS_0 count mismatch")
            for v_i, (j4, w4) in enumerate(zip(joints4, weights)):
                for j_idx, w_val in zip(j4, w4):
                    require(w_val >= -1e-6 and math.isfinite(w_val), f"{path}: invalid weight at vertex {v_i}")
                    if w_val > 0.0:
                        require(0 <= j_idx < len(joint_nodes), f"{path}: out-of-range joint index {j_idx} at vertex {v_i}")
                s = sum(w4)
                require(abs(s - 1.0) <= 1e-4, f"{path}: vertex {v_i} weight sum {s:.6f} != 1.0")

    anims = gltf.get("animations", [])
    require(1 <= len(anims) <= 64, f"{path}: expected 1..64 animations, got {len(anims)}")
    for anim in anims:
        name = anim.get("name", "")
        for s_i, sampler in enumerate(anim.get("samplers", [])):
            times = [t[0] for t in read_accessor_floats(gltf, bin_blob, sampler["input"], 1)]
            require(len(times) <= 4096, f"{path}: animation '{name}' sampler {s_i} exceeds 4096 frames")
            for k in range(1, len(times)):
                require(times[k] > times[k - 1], f"{path}: non-increasing keyframe time in '{name}'")
            if name == "IDLE":
                require(len(times) == 48, f"{path}: IDLE must have 48 samples (no duplicate 49th closing sample), got {len(times)}")

    if expect_textured:
        images = gltf.get("images", [])
        require(len(images) >= 1, f"{path}: expected embedded PBR textures in images[]")
        for img_i, img in enumerate(images):
            bv = gltf["bufferViews"][img["bufferView"]]
            start = bv.get("byteOffset", 0)
            require(start % 4 == 0, f"{path}: image[{img_i}] bufferView not 4-byte aligned ({start})")
            blob = bin_blob[start : start + bv["byteLength"]]
            require(blob.startswith(PNG_MAGIC), f"{path}: image[{img_i}] lacks valid PNG magic header")

    print(f"[PASS] GLB binary & skinning audit: {path.name} ({path.stat().st_size:,} B, {len(joint_nodes)} joints, {len(anims)} clips)")


def first_existing(directory: pathlib.Path, candidates: Tuple[str, ...]) -> pathlib.Path | None:
    for name in candidates:
        p = directory / name
        if p.exists():
            return p
    return None


def verify_sidecars_and_reports(artifacts_dir: pathlib.Path) -> None:
    rig_path = first_existing(artifacts_dir, ("rig.json", "rig_manifest.json"))
    bind_path = first_existing(artifacts_dir, ("bindings.json",))
    anim_path = first_existing(artifacts_dir, ("animation.json", "animations.json"))
    motion_path = first_existing(artifacts_dir, ("motion_manifest.json", "motion_report.json"))
    pose_path = first_existing(artifacts_dir, ("pose_manifest.json", "pose_report.json"))
    glb_files = sorted(artifacts_dir.glob("*.glb"))
    found = [p for p in (rig_path, bind_path, anim_path, motion_path, pose_path) if p is not None]
    require(
        bool(found) or bool(glb_files),
        f"{artifacts_dir}: no Wave 5 sidecars, reports or GLBs found; nothing was verified",
    )

    if rig_path is not None:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        joints = rig.get("joints", [])
        if joints:
            names = [j["name"] for j in joints]
            require(names == EXPECTED_JOINTS, f"{rig_path.name} joint list {names} != {EXPECTED_JOINTS}")
            seen: Dict[str, int] = {}
            for idx, j in enumerate(joints):
                parent = j.get("parent")
                if parent is not None:
                    parent_idx = parent if isinstance(parent, int) else seen.get(parent, 999999)
                    require(parent_idx < idx, f"{rig_path.name} joint '{j['name']}' violates parent-first ordering")
                seen[j["name"]] = idx
            print(f"[PASS] {rig_path.name} parent-first hierarchy ({len(joints)} joints)")

    if bind_path is not None:
        bindings = json.loads(bind_path.read_text(encoding="utf-8"))
        parts = bindings.get("bindings", bindings.get("parts", []))
        require(len(parts) >= 58, f"{bind_path.name} expected >= 58 bound parts on helmet_cuirass, got {len(parts)}")
        print(f"[PASS] {bind_path.name} part coverage ({len(parts)} parts)")

    if anim_path is not None:
        anim = json.loads(anim_path.read_text(encoding="utf-8"))
        clips = {c["name"]: c for c in anim.get("clips", [])}
        for cname, (frames, looping) in EXPECTED_CLIPS.items():
            require(cname in clips, f"{anim_path.name} missing clip '{cname}'")
            c = clips[cname]
            c_frames = c.get("frame_count", c.get("frames", c.get("sample_count", len(c.get("samples", [])))))
            require(c_frames == frames, f"clip '{cname}' frame count {c_frames} != {frames}")
            require(bool(c.get("looping", c.get("loop", False))) == looping, f"clip '{cname}' loop flag mismatch")
        print(f"[PASS] {anim_path.name} clip table ({len(clips)} clips @ 24 fps)")

    if motion_path is not None:
        motion = json.loads(motion_path.read_text(encoding="utf-8"))
        intersections = motion.get("intersections", motion.get("intersection_count", -1))
        moving_min = float(motion.get("moving_min_distance", motion.get("moving_min", motion.get("min_moving_clearance", 0.0))))
        static_min = float(motion.get("static_min_distance", motion.get("static_min", 0.0)))
        require(intersections == 0, f"{motion_path.name} intersections = {intersections} (expected 0)")
        require(moving_min >= 0.25, f"{motion_path.name} moving_min {moving_min:.4f} u < 0.25 u gate")
        require(static_min >= 0.15, f"{motion_path.name} static_min {static_min:.4f} u < 0.15 u gate")
        print(f"[PASS] {motion_path.name} clearance gates (0 intersections, moving_min = {moving_min:.4f} u, static_min = {static_min:.4f} u)")

    if pose_path is not None:
        pose = json.loads(pose_path.read_text(encoding="utf-8"))
        edge_drift = float(pose.get("edge_drift", pose.get("max_edge_drift", 1.0)))
        socket_drift = float(pose.get("socket_drift", pose.get("max_socket_drift", 1.0)))
        require(edge_drift <= 1e-5, f"{pose_path.name} edge_drift {edge_drift:.6e} > 1e-5")
        require(socket_drift <= 1e-4, f"{pose_path.name} socket_drift {socket_drift:.6e} > 1e-4")
        print(f"[PASS] {pose_path.name} drift gates (edge_drift = {edge_drift:.2e}, socket_drift = {socket_drift:.2e})")

    for glb_file in glb_files:
        is_tex = "surface" in glb_file.name or "textured" in glb_file.name
        j_count = 6 if "helmet_cuirass" in glb_file.name else None
        verify_animated_glb(glb_file, expect_textured=is_tex, expected_joint_count=j_count)


def verify_static_glbs(cli: pathlib.Path, repo_dir: pathlib.Path) -> None:
    """Rebuild the four static GLBs and compare them with the frozen Wave 4 baseline.

    The digests are per target: they are enforced on Linux x86_64 and only reported elsewhere.
    """
    strict = (platform.system(), platform.machine()) == ("Linux", "x86_64")
    with tempfile.TemporaryDirectory() as d:
        for key, (exp_bytes, exp_sha) in EXPECTED_STATIC_GLBS.items():
            fixture, mode = key.split("_")
            out = pathlib.Path(d) / f"{key}.glb"
            cmd = [str(cli), "build", fixture, str(out)] + (["--master"] if mode == "master" else [])
            subprocess.run(cmd, cwd=repo_dir, check=True, stdout=subprocess.DEVNULL)
            got_bytes, got_sha = out.stat().st_size, sha256_hex(out)
            if strict:
                require(got_bytes == exp_bytes, f"static {key}: {got_bytes} B != frozen {exp_bytes} B")
                require(got_sha == exp_sha, f"static {key}: sha256 {got_sha} != frozen {exp_sha}")
                print(f"[PASS] static {key} byte-identical to the frozen baseline ({got_bytes:,} B)")
            else:
                print(f"[INFO] static {key} on {platform.system()} {platform.machine()}: {got_bytes:,} B sha256 {got_sha} (not enforced off Linux x86_64)")


def run_repo_suite(repo_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    def run_cmd(cmd: List[str]) -> None:
        print(f"==> {' '.join(cmd)}")
        subprocess.run(cmd, cwd=repo_dir, check=True)

    run_cmd(["cargo", "test", "--workspace", "--locked"])
    run_cmd(["cargo", "clippy", "--no-deps", "--all-targets", "--", "-D", "warnings"])
    run_cmd(["cargo", "fmt", "--all", "--", "--check"])
    run_cmd(["cargo", "build", "--release", "-p", "armature-cli"])

    cli = repo_dir / "target" / "release" / "armature-cli"
    if not cli.exists():
        cli = repo_dir / "target" / "release" / "armature"

    verify_static_glbs(cli, repo_dir)

    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        run_cmd([str(cli), "rig", "helmet_cuirass", "--out", d1])
        run_cmd([str(cli), "rig", "helmet_cuirass", "--out", d2])
        for p1 in sorted(pathlib.Path(d1).glob("*.json")):
            p2 = pathlib.Path(d2) / p1.name
            require(p2.exists() and p1.read_bytes() == p2.read_bytes(), f"non-deterministic repeat output: {p1.name}")
        print("[PASS] byte-identical repeat determinism on `rig helmet_cuirass`")

    out_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([str(cli), "rig", "helmet_cuirass", "--out", str(out_dir)])
    run_cmd([str(cli), "validate-rig", "helmet_cuirass", "--rig", str(out_dir)])
    run_cmd([str(cli), "validate-rig", "helmet_cuirass", "--rig", str(out_dir), "--master"])
    run_cmd([str(cli), "animate", "helmet_cuirass", "--rig", str(out_dir), "--out", str(out_dir / "helmet_cuirass_animated.glb")])
    run_cmd([str(cli), "animate", "deformable_limb", "--out", str(out_dir / "deformable_limb_animated.glb")])
    run_cmd([str(cli), "check-motion", "helmet_cuirass", "--rig", str(out_dir), "--out", str(out_dir)])
    run_cmd([str(cli), "pose", "helmet_cuirass", "--rig", str(out_dir), "--clip", "LOOK_LEFT", "--frame", "12", "--out", str(out_dir)])
    verify_sidecars_and_reports(out_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Armature Wave 5 contracts, GLB 2.0 skinning, and motion gates.")
    ap.add_argument("--repo", type=pathlib.Path, help="Path to local Armature repository")
    ap.add_argument("--run-cli", action="store_true", help="Run cargo test/clippy/fmt and CLI gates against --repo")
    ap.add_argument("--artifacts-dir", type=pathlib.Path, help="Directory containing Wave 5 JSON sidecars / GLBs")
    args = ap.parse_args()

    if not args.run_cli and not args.artifacts_dir:
        ap.print_help()
        return 2

    try:
        if args.run_cli:
            require(args.repo is not None and args.repo.is_dir(), "--run-cli requires a valid --repo directory")
            target_out = args.artifacts_dir or (args.repo / "target" / "wave5_verify")
            run_repo_suite(args.repo, target_out)
        elif args.artifacts_dir:
            require(args.artifacts_dir.is_dir(), f"not a directory: {args.artifacts_dir}")
            verify_sidecars_and_reports(args.artifacts_dir)
    except (CheckFailure, subprocess.CalledProcessError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    print("[ALL WAVE 5 VERIFICATION GATES PASSED]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
