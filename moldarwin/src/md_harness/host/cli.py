"""CLI entrypoint for profile installation and specialist discovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from md_harness.host.capabilities import PROBES, capabilities
from md_harness.host.installer import export_antigravity_plugin, install_profile, run_doctor
from md_harness.host.packs import list_packs, route_domain_pack
from md_harness.host.profiles import list_profiles


def _emit(payload: dict[str, Any], as_json: bool, text_lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for line in text_lines:
            print(line)


def build_parser(prog: str = "md-harness") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Compile and install MolDarwin declarative profiles for Codex CLI and Claude Code.",
    )
    parser.add_argument("--json", action="store_true", dest="json_global", help="Emit JSON output")
    subparsers = parser.add_subparsers(dest="command", required=True)

    call = subparsers.add_parser("call", help="Invoke a native specialist and return JSON")
    call.add_argument("pillar", choices=tuple(PROBES))
    call.add_argument("operation", help="Local specialist operation or managed runner command")
    call.add_argument("arguments", nargs=argparse.REMAINDER)

    p_caps = subparsers.add_parser("capabilities", help="Query the Lead's specialist interfaces")
    p_caps.add_argument("--role", choices=tuple(PROBES), help="Query only this specialist")
    p_caps.add_argument(
        "--check-tools", action="store_true", help="Check installed command registration and --help"
    )
    p_caps.add_argument(
        "--check-mcp", action="store_true", help="Also start local MCP servers to check registrations"
    )
    p_caps.add_argument("--repo-root", type=Path, help="Path to moldarwin root")
    p_caps.add_argument("--json", action="store_true", help="Include full native reports")

    p_list = subparsers.add_parser("list-profiles", help="List available declarative profiles")
    p_list.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output")

    p_packs = subparsers.add_parser("list-packs", help="List available evolving scientific domain packs")
    p_packs.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_packs.add_argument("--json", action="store_true", help="Emit JSON output")

    p_route = subparsers.add_parser("route", help="Auto-route a scientific workspace/brief to its matching Domain Pack")
    p_route.add_argument("--input", dest="inputs", action="append", default=[], help="Workspace input filename (repeatable)")
    p_route.add_argument("--deliverable", default="", help="Expected deliverable filename (e.g. solution.py)")
    p_route.add_argument("--brief", type=Path, default=None, help="Optional task brief text file")
    p_route.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_route.add_argument("--json", action="store_true", help="Emit JSON output")

    p_doc = subparsers.add_parser("doctor", help="Validate profiles, packs, skills, and optional target install")
    p_doc.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_doc.add_argument("--target", type=Path, default=None, help="Installed target workspace to verify")
    p_doc.add_argument("--live", action="store_true", help="Probe installed hosts in isolated local sessions")
    p_doc.add_argument("--host", choices=("codex", "claude", "both"), help="Select installed hosts to verify")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")

    unified = prog == "moldarwin"
    p_init = subparsers.add_parser("init", help="Install a profile (+ optional domain pack) into a target directory")
    p_init.add_argument(
        "--host",
        choices=("codex", "claude", "both", "antigravity"),
        required=not unified,
        help="Target agent host",
    )
    p_init.add_argument("--profile", required=not unified, help="Profile name (e.g. lead-smdd, lead-e2e)")
    p_init.add_argument("--pack", default=None, help="Optional active scientific Domain Pack ID (e.g. pack-ligand-sar)")
    p_init.add_argument(
        "--executor-model",
        default=None,
        help="Optional EASE executor model profile name (e.g. deepseek-v4.1-flash-1017)",
    )
    p_init.add_argument("--target", type=Path, required=not unified, help="Target workspace directory")
    p_init.add_argument("--transfer-bank", type=Path, help="Freeze admitted reviews and execution recipes from an offline bank")
    p_init.add_argument(
        "--codex-home",
        type=Path,
        default=None,
        help="Optional CODEX_HOME directory for also installing skills under <codex-home>/skills/",
    )
    p_init.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_init.add_argument("--json", action="store_true", help="Emit JSON output")

    if unified:
        p_init.set_defaults(host="both", profile="lead-e2e")
        p_init.description = "Install lead-e2e for Codex and Claude Code by default."
        start = subparsers.add_parser(
            "start",
            help="Launch an installed interactive host",
            epilog="Place host arguments after --, for example moldarwin start . --host codex -- --help",
        )
        start.add_argument("--host", choices=("codex", "claude"), help="Prefer Codex if both are available")
        for command in (p_init, p_doc, start):
            command.add_argument("directory", metavar="DIR", type=Path, nargs="?", help="Workspace directory")

    p_plugin = subparsers.add_parser(
        "export-plugin",
        help="Export a self-contained Antigravity Plugin bundle from a MolDarwin profile",
    )
    p_plugin.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination plugin directory (e.g. ~/.gemini/config/plugins/moldarwin)",
    )
    p_plugin.add_argument(
        "--profile",
        default="lead-e2e",
        help="MolDarwin profile to bundle (default: lead-e2e)",
    )
    p_plugin.add_argument(
        "--pack",
        default=None,
        help="Optional active scientific Domain Pack ID",
    )
    p_plugin.add_argument(
        "--executor-model",
        default=None,
        help="Optional EASE executor model profile name",
    )
    p_plugin.add_argument(
        "--plugin-name",
        default="moldarwin",
        help="Global Antigravity plugin name in plugin.json (default: moldarwin)",
    )
    p_plugin.add_argument(
        "--display-name",
        default="MolDarwin Scientific Harness",
        help="Human-readable displayName in plugin.json",
    )
    p_plugin.add_argument("--version", default="0.2.0", help="Semantic version string")
    p_plugin.add_argument(
        "--disabled",
        action="store_true",
        help="Export plugin with disabled=true by default",
    )
    p_plugin.add_argument(
        "--portable",
        action="store_true",
        help="Omit machine-local fallback paths in hooks/run_md_guard.sh for repository publishing",
    )
    p_plugin.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_plugin.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        from md_harness.dispatch.pillars import inherit_console_path

        inherit_console_path()
    parser = build_parser()
    return dispatch(parser.parse_args(argv))


def dispatch(args: argparse.Namespace) -> int:
    as_json = bool(getattr(args, "json", False) or args.json_global)

    try:
        if args.command == "call":
            from md_harness.dispatch.pillars import call_cli

            return call_cli(args.pillar, args.operation, args.arguments)
        if args.command == "capabilities":
            report = capabilities(role=args.role, repo_root=args.repo_root)
            lines = []
            for name, item in report["roles"].items():
                lines.extend([
                    f"{name} [{item.get('error', 'available')}] {item['summary']}",
                    f"  Skills  {', '.join(item['skills'])}",
                    f"  Tools   {', '.join(item['cli_tools'])}",
                    f"  Query   {' '.join(item['command'])}",
                ])
                if item["missing_cli_tools"]:
                    lines.append("  Missing " + ", ".join(item["missing_cli_tools"]))
            if args.check_tools or args.check_mcp:
                from .tool_checks import check_tools

                checks = check_tools(report, mcp=args.check_mcp)
                report["checks"] = checks
                report["ok"] = checks["ok"]
                for tool, status in checks["cli"].items():
                    lines.append(f"CLI {tool} [{status}]")
                for name, server in checks["mcp"].items():
                    lines.append(f"MCP {name} [{server.get('error', 'ok')}]")
            _emit(report, as_json, lines)
            return 0 if report["ok"] else 1

        if args.command == "list-profiles":
            profiles = list_profiles(repo_root=args.repo_root)
            payload = {
                "ok": True,
                "profiles": [p.to_dict() for p in profiles],
            }
            lines = [
                f"{p.name:16s} [{p.role:8s}] skills={len(p.skills)} subagents={len(p.subagents)} — {p.summary}"
                for p in profiles
            ]
            _emit(payload, as_json, lines)
            return 0

        if args.command == "list-packs":
            packs = list_packs(repo_root=args.repo_root)
            payload = {"ok": True, "packs": [p.to_dict() for p in packs]}
            lines = [
                f"{p.pack_id:24s} [{p.generation:5s}] cli={','.join(p.cli_tools):28s} — {p.domain}"
                for p in packs
            ]
            _emit(payload, as_json, lines)
            return 0

        if args.command == "route":
            brief_txt = args.brief.read_text(encoding="utf-8") if args.brief else ""
            res = route_domain_pack(
                input_files=args.inputs,
                brief_text=brief_txt,
                deliverable=args.deliverable,
                repo_root=args.repo_root,
            )
            lines = [
                f"routed_pack={res.get('pack_id')} ({res.get('generation')}) score={res.get('score')} "
                f"margin={res.get('margin_over_runner_up')} signals={','.join(res.get('signals', []))}"
            ]
            _emit(res, as_json, lines)
            return 0 if res.get("ok") else 1

        if args.command == "doctor":
            report = run_doctor(
                repo_root=args.repo_root, target=args.target, live=args.live, requested_host=args.host
            )
            lines = [f"doctor ok={report['ok']} repo_root={report['repo_root']}"]
            for p in report["profiles"]:
                status = "OK" if p["ok"] else "ERR"
                lines.append(
                    f"  [{status}] {p['name']} ({p['role']}) skills={len(p['skills'])} "
                    f"entry_lines={p['entry_lines']}"
                )
            for pk in report.get("packs", []):
                status = "OK" if pk["ok"] else "ERR"
                lines.append(
                    f"  [{status}] {pk['pack_id']} ({pk['generation']}) cli={','.join(pk['cli_tools'])} "
                    f"entry_lines={pk['entry_lines']}"
                )
            for probe in report["host_probes"]:
                checks = ", ".join(
                    f"{name}={value['status']}" for name, value in probe["checks"].items()
                )
                lines.append(f"  {probe['host']} (isolated) {checks}")
                lines.extend(f"  WARNING: {warning}" for warning in probe.get("warnings", []))
            for err in report["errors"]:
                lines.append(f"  ERROR: {err}")
            _emit(report, as_json, lines)
            return 0 if report["ok"] else 1

        if args.command == "init":
            manifest = install_profile(
                host=args.host,
                profile_name=args.profile,
                target=args.target,
                transfer_bank=args.transfer_bank,
                pack_name=args.pack,
                executor_model=args.executor_model,
                codex_home=args.codex_home,
                repo_root=args.repo_root,
            )
            payload = {"ok": True, **manifest}
            lines = [
                f"Installed profile '{manifest['profile']}' (pack={manifest.get('pack_id') or 'none'}, "
                f"executor={manifest.get('executor_model') or 'none'}) "
                f"for host '{manifest['host']}' into {manifest['target']}",
                f"  entry: {manifest['entry_doc']} ({manifest['entry_doc_lines']} lines)",
                f"  skills: {', '.join(manifest['skills'])}",
                f"  subagents: {', '.join(manifest['subagents']) or 'none'}",
                f"  manifest: {manifest['manifest_path']}",
            ]
            for backup in manifest["backups"]:
                lines.append(f"  Saved locally modified file at {backup}")
            if "codex" in manifest["hosts"]:
                lines.append("  Review project trust and approve the two md-guard commands in Codex /hooks.")
            _emit(payload, as_json, lines)
            return 0

        if args.command == "export-plugin":
            summary = export_antigravity_plugin(
                output_dir=args.output_dir,
                profile_name=args.profile,
                pack_name=args.pack,
                executor_model=args.executor_model,
                plugin_name=args.plugin_name,
                display_name=args.display_name,
                version=args.version,
                disabled=args.disabled,
                portable=args.portable,
                repo_root=args.repo_root,
            )
            payload = {"ok": True, **summary}
            lines = [
                f"Exported Antigravity plugin '{summary['plugin_name']}' "
                f"(profile={summary['profile']}, pack={summary.get('pack_id') or 'none'}) "
                f"into {summary['output_dir']}",
                f"  rules: rules/AGENTS.md ({summary['rules_lines']} lines)",
                f"  skills: {', '.join(summary['skills'])}",
                f"  subagents: {', '.join(summary['subagents']) or 'none'}",
                f"  hooks_enabled: {summary['hooks_enabled']}",
            ]
            _emit(payload, as_json, lines)
            return 0
    except (OSError, ValueError) as exc:
        err_payload = {"ok": False, "error": str(exc)}
        if as_json:
            print(json.dumps(err_payload, indent=2, sort_keys=True))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
