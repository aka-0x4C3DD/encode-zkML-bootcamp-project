#!/usr/bin/env python3
"""Generate deterministic CycloneDX 1.5, SPDX 2.3 SBOMs, and sorted SHA256SUMS."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404 - invokes static uv export commands with shell=False
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

_REPO_SLUG = "https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project"
_SPDX_ID_RE = re.compile(r"[^A-Za-z0-9.-]+")


def _resolve_epoch() -> int:
    """Resolve deterministic build timestamp from SOURCE_DATE_EPOCH or fixed default."""
    raw_env = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    return int(raw_env) if raw_env else 1767225600


def _resolve_safe_dir(raw_path: Path, repo_root: Path) -> Path:
    """Resolve directory path and enforce containment within repo_root or system tempdir."""
    base = repo_root.resolve()
    candidate = raw_path if raw_path.is_absolute() else (base / raw_path)
    resolved = candidate.resolve()
    allowed_roots = (base, Path(tempfile.gettempdir()).resolve())
    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Unsafe directory outside repo or temp root: {resolved}")
    return resolved


def _iso_utc(epoch: int) -> str:
    """Format a POSIX epoch integer as a canonical UTC ISO-8601 timestamp."""
    dt = datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _deterministic_uuid(variant: str, epoch: int, kind: str) -> str:
    """Return deterministic UUIDv5 for reproducible SBOM identifiers."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{_REPO_SLUG}/{kind}/{variant}/{epoch}"))


def _run_uv_cdx_export(repo_root: Path, variant: str) -> dict[str, Any]:
    """Export CycloneDX 1.5 JSON for core or runtime (fhe+zkp) dependency graph."""
    if not shutil.which("uv"):
        raise RuntimeError("'uv' executable not found on PATH.")
    if variant == "runtime":
        proc = subprocess.run(  # nosec B603, B607 - static args, shell=False
            [  # noqa: S607
                "uv",
                "export",
                "--frozen",
                "--no-dev",
                "--extra",
                "fhe",
                "--extra",
                "zkp",
                "--preview-features",
                "sbom-export",
                "--format",
                "cyclonedx1.5",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    else:
        proc = subprocess.run(  # nosec B603, B607 - static args, shell=False
            [  # noqa: S607
                "uv",
                "export",
                "--frozen",
                "--no-dev",
                "--preview-features",
                "sbom-export",
                "--format",
                "cyclonedx1.5",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    return dict(json.loads(proc.stdout))


def _normalize_cyclonedx(bom: dict[str, Any], variant: str, epoch: int) -> dict[str, Any]:
    """Normalize CycloneDX serialNumber and timestamp for reproducible outputs."""
    bom["serialNumber"] = f"urn:uuid:{_deterministic_uuid(variant, epoch, 'cyclonedx')}"
    metadata = bom.setdefault("metadata", {})
    metadata["timestamp"] = _iso_utc(epoch)
    return bom


def _spdx_id(prefix: str, value: str) -> str:
    """Build a valid SPDXRef identifier from an arbitrary string."""
    cleaned = _SPDX_ID_RE.sub("-", value).strip("-") or "unknown"
    return f"SPDXRef-{prefix}-{cleaned}"


def _extract_cdx_download_and_hashes(
    comp: dict[str, Any],
) -> tuple[str, list[dict[str, str]]]:
    """Extract download URL and SHA-256 checksums from CycloneDX externalReferences."""
    url = "NOASSERTION"
    checksums: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    for ref in comp.get("externalReferences", []):
        if url == "NOASSERTION" and ref.get("url"):
            url = str(ref["url"])
        for h_entry in ref.get("hashes", []):
            alg = str(h_entry.get("alg", ""))
            content = str(h_entry.get("content", ""))
            if alg == "SHA-256" and content and content not in seen_hashes:
                seen_hashes.add(content)
                checksums.append({"algorithm": "SHA256", "checksumValue": content})
    return url, checksums


def _component_to_spdx_package(comp: dict[str, Any], idx: int) -> tuple[str, dict[str, Any]]:
    """Convert one CycloneDX component into an SPDX 2.3 package dictionary."""
    bom_ref = str(comp.get("bom-ref") or f"{comp.get('name', 'pkg')}-{idx}")
    spdx_id = _spdx_id(f"Pkg-{idx}", bom_ref)
    url, checksums = _extract_cdx_download_and_hashes(comp)
    pkg: dict[str, Any] = {
        "SPDXID": spdx_id,
        "name": str(comp.get("name", "")),
        "versionInfo": str(comp.get("version", "")),
        "downloadLocation": url,
        "filesAnalyzed": False,
        "licenseConcluded": "NOASSERTION",
        "licenseDeclared": "NOASSERTION",
        "copyrightText": "NOASSERTION",
    }
    if checksums:
        pkg["checksums"] = checksums
    purl = comp.get("purl")
    if purl:
        pkg["externalRefs"] = [
            {
                "referenceCategory": "PACKAGE-MANAGER",
                "referenceType": "purl",
                "referenceLocator": str(purl),
            }
        ]
    return bom_ref, pkg


def _build_spdx_relationships(
    cdx: dict[str, Any],
    ref_to_spdx: dict[str, str],
    root_spdx_id: str,
) -> list[dict[str, str]]:
    """Map CycloneDX dependency edges to SPDX 2.3 relationships."""
    rels: list[dict[str, str]] = [
        {
            "spdxElementId": "SPDXRef-DOCUMENT",
            "relationshipType": "DESCRIBES",
            "relatedSpdxElement": root_spdx_id,
        }
    ]
    for dep in cdx.get("dependencies", []):
        src = ref_to_spdx.get(str(dep.get("ref", "")))
        if not src:
            continue
        for child_ref in dep.get("dependsOn", []):
            dst = ref_to_spdx.get(str(child_ref))
            if dst:
                rels.append(
                    {
                        "spdxElementId": src,
                        "relationshipType": "DEPENDS_ON",
                        "relatedSpdxElement": dst,
                    }
                )
    return rels


def _cyclonedx_to_spdx(cdx: dict[str, Any], variant: str, epoch: int) -> dict[str, Any]:
    """Derive an SPDX 2.3 JSON document strictly from the resolved CycloneDX graph."""
    root_comp = cdx.get("metadata", {}).get("component", {})
    root_ref = str(root_comp.get("bom-ref", "zkml-emotion-1@1.0.0"))
    root_id = "SPDXRef-Package-root"
    ref_to_spdx: dict[str, str] = {root_ref: root_id}
    packages: list[dict[str, Any]] = [
        {
            "SPDXID": root_id,
            "name": str(root_comp.get("name", "zkml-emotion")),
            "versionInfo": str(root_comp.get("version", "1.0.0")),
            "downloadLocation": _REPO_SLUG,
            "filesAnalyzed": False,
            "licenseConcluded": "Unlicense",
            "licenseDeclared": "Unlicense",
            "copyrightText": "NOASSERTION",
        }
    ]
    for idx, comp in enumerate(cdx.get("components", []), start=1):
        bom_ref, pkg = _component_to_spdx_package(comp, idx)
        ref_to_spdx[bom_ref] = pkg["SPDXID"]
        packages.append(pkg)

    doc_uuid = _deterministic_uuid(variant, epoch, "spdx")
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"zkml-emotion-{variant}",
        "documentNamespace": f"https://spdx.org/spdxdocs/zkml-emotion-{variant}-{epoch}-{doc_uuid}",
        "creationInfo": {
            "created": _iso_utc(epoch),
            "creators": ["Tool: zkml-emotion-sbom-generator-1.0"],
            "licenseListVersion": "3.25",
        },
        "packages": packages,
        "relationships": _build_spdx_relationships(cdx, ref_to_spdx, root_id),
    }


def _sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_checksum_targets(dist_dir: Path | None, sbom_files: list[Path]) -> list[Path]:
    """Collect SBOM files and built distribution archives to include in SHA256SUMS."""
    targets = list(sbom_files)
    if dist_dir is not None and dist_dir.is_dir():
        for pattern in ("*.whl", "*.tar.gz"):
            targets.extend(sorted(dist_dir.glob(pattern)))
    return sorted({path.resolve() for path in targets}, key=lambda p: p.name)


def _write_sha256sums(checksums_path: Path, targets: list[Path]) -> None:
    """Write sorted SHA256SUMS file with paths relative to checksums_path.parent."""
    base_dir = checksums_path.parent.resolve()
    entries: list[tuple[str, str]] = []
    for path in targets:
        rel_str = Path(os.path.relpath(path, base_dir)).as_posix()
        entries.append((rel_str, _sha256_file(path)))
    entries.sort(key=lambda item: item[0])
    lines = [f"{digest}  {rel_path}" for rel_path, digest in entries]
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verify_checksum_line(base_dir: Path, line: str) -> bool:
    """Verify a single SHA256SUMS line and print any error to stderr."""
    parts = line.split("  ", maxsplit=1)
    if len(parts) != 2:
        print(f"ERROR: Malformed checksum line: {line}", file=sys.stderr)
        return False
    expected, rel_path = parts
    target = (base_dir / rel_path).resolve()
    if not target.is_file():
        print(f"ERROR: Missing checksum target: {target}", file=sys.stderr)
        return False
    actual = _sha256_file(target)
    if actual != expected:
        print(
            f"ERROR: Checksum mismatch for {rel_path}: {actual} != {expected}",
            file=sys.stderr,
        )
        return False
    return True


def _verify_sha256sums(checksums_path: Path) -> int:
    """Verify every digest listed in SHA256SUMS and return nonzero on mismatch."""
    if not checksums_path.is_file():
        print(f"ERROR: Checksum manifest not found: {checksums_path}", file=sys.stderr)
        return 1
    lines = [ln for ln in checksums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        print(f"ERROR: Empty checksum manifest: {checksums_path}", file=sys.stderr)
        return 1
    base_dir = checksums_path.parent.resolve()
    return 0 if all(_verify_checksum_line(base_dir, line) for line in lines) else 1


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write deterministic formatted JSON with trailing newline."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def generate_all(repo_root: Path, out_dir: Path, dist_dir: Path | None) -> Path:
    """Generate CycloneDX 1.5 + SPDX 2.3 SBOMs and sorted SHA256SUMS."""
    safe_out_dir = _resolve_safe_dir(out_dir, repo_root)
    safe_dist_dir = _resolve_safe_dir(dist_dir, repo_root) if dist_dir is not None else None
    safe_out_dir.mkdir(parents=True, exist_ok=True)
    epoch = _resolve_epoch()
    sbom_files: list[Path] = []
    for variant in ("core", "runtime"):
        cdx = _normalize_cyclonedx(_run_uv_cdx_export(repo_root, variant), variant, epoch)
        spdx = _cyclonedx_to_spdx(cdx, variant, epoch)
        cdx_path = safe_out_dir / f"zkml-emotion-{variant}.cdx.json"
        spdx_path = safe_out_dir / f"zkml-emotion-{variant}.spdx.json"
        _write_json(cdx_path, cdx)
        _write_json(spdx_path, spdx)
        sbom_files.extend([cdx_path, spdx_path])

    checksums_path = safe_out_dir / "SHA256SUMS"
    targets = _collect_checksum_targets(safe_dist_dir, sbom_files)
    _write_sha256sums(checksums_path, targets)
    return checksums_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for SBOM generation and verification."""
    parser = argparse.ArgumentParser(description="Generate CycloneDX/SPDX SBOMs and SHA256SUMS.")
    parser.add_argument("--out-dir", type=Path, default=Path("sbom"))
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for SBOM generation and SHA-256 verification."""
    args = _parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    try:
        safe_out_dir = _resolve_safe_dir(args.out_dir, repo_root)
        safe_dist_dir = None if args.verify_only else _resolve_safe_dir(args.dist_dir, repo_root)
    except ValueError as exc:
        print(f"[sbom] {exc}", file=sys.stderr)
        return 2

    checksums_path = safe_out_dir / "SHA256SUMS"
    if args.verify_only:
        rc = _verify_sha256sums(checksums_path)
        if rc == 0:
            print(f"[sbom] Verified SHA256SUMS at {checksums_path}")
        return rc

    generated = generate_all(repo_root, safe_out_dir, safe_dist_dir)
    rc = _verify_sha256sums(generated)
    if rc == 0:
        print(f"[sbom] Generated and verified SBOMs + {generated}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
