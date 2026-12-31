"""Unified CLI: `sori <command>` or `python -m sori <command>`.

Flow (state machine enforces order, --force overrides):
  init-character -> capture/import -> preprocess -> train -> sweep
  -> audition -> approve -> generate
Plus: score, backup, doctor, status, setup-pc, benchmark.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from . import __version__
from .config import (REGISTRY, SENTENCES_EXAMPLE, Layout,
                     character_dir, list_characters, load_character,
                     template_yaml)
from .errors import SoriError
from .state import State


# --------------------------------------------------------------- registry
def _registry():
    if REGISTRY.is_file():
        try:
            reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
        except (ValueError, OSError) as e:
            # never silently reset: the next _register/_save would
            # overwrite the file and lose every character + active
            raise SoriError(f"registry {REGISTRY} is unreadable "
                            f"({e}); fix or remove it, then rerun")
        if not isinstance(reg, dict) \
                or not isinstance(reg.get("characters"), dict) \
                or reg.get("active") is not None \
                and not isinstance(reg.get("active"), str):
            raise SoriError(f"registry {REGISTRY} has an unexpected "
                            f"shape; fix or remove it, then rerun")
        reg.setdefault("active", None)
        return reg
    return {"characters": {}, "active": None}


def _save_registry(reg):
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_name(f".registry.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(REGISTRY)


def _register(name):
    reg = _registry()
    reg["characters"][name] = {"dir": f"characters/{name}"}
    _save_registry(reg)


# ---------------------------------------------------------------- helpers
def _load(args):
    cfg, layout = load_character(args.character)
    return cfg, layout, State(layout)


def _transition(state, command, stage, inputs, outputs, force, note=""):
    forced = state.require(command, force=force)
    dropped = state.record(stage, inputs=inputs, outputs=outputs,
                           forced=forced, note=note)
    print(f"stage: {stage}" + (f" (invalidated {dropped})" if dropped else "")
          + (" [forced]" if forced else ""))
    return 0


# --------------------------------------------------------------- commands
def cmd_init_character(args):
    base = character_dir(args.name)
    if base.exists() and not base.is_dir():
        raise SoriError(f"{base} exists and is not a directory")
    if base.exists() and any(base.iterdir()) and not args.force:
        raise SoriError(f"{base} already exists; use --force to refill "
                        f"missing files (existing data is kept)")
    layout = Layout(base).ensure()
    if not layout.config.is_file():
        # --force refills missing files only; never overwrite an
        # edited character.yaml (that would destroy the user's config)
        layout.config.write_text(template_yaml(args.name), encoding="utf-8")
    if not layout.sentences.is_file():
        # from the package constant, not characters/_template/:
        # a wheel install has no _template and used to seed an
        # empty header-only sentences.txt
        layout.sentences.write_text(SENTENCES_EXAMPLE,
                                    encoding="utf-8")
    _register(args.name)
    print(f"initialized {base}\n"
          f"  edit character.yaml (paths, hosts, references, sentences)\n"
          f"  put reference clips in refs/, sentences in sentences.txt\n"
          f"  next: sori capture --character {args.name}")
    return 0


def cmd_capture(args):
    from . import dataset
    cfg, layout, state = _load(args)
    state.require("capture", force=args.force)
    sentences = args.sentences or layout.sentences
    out = dataset.capture(cfg, layout, sentences, model=args.model,
                          start_index=args.start_index,
                          parallel=args.parallel, only=args.only)
    return _transition(state, "capture", "dataset",
                       [layout.config, sentences], out, args.force)


def cmd_import(args):
    from . import dataset
    cfg, layout, state = _load(args)
    state.require("import", force=args.force)
    out = dataset.import_audio(
        cfg, layout, args.input, args.language,
        start_index=args.start_index,
        vocal_isolation_cmd=args.vocal_isolation_cmd,
        transcribe_cmd=args.transcribe_cmd,
        separate=args.separate, transcribe=args.transcribe,
        whisper_model=args.whisper_model,
        subtitles=args.subtitles, diarize=args.diarize,
        speakers=args.speakers, keep_speaker=args.keep_speaker,
        diarize_threshold=args.diarize_threshold,
        segment_min_s=args.segment_min_s,
        segment_max_s=args.segment_max_s)
    if not out:
        print("no transcribed clips yet; fill transcripts, then rerun "
              "or merge manually before preprocess")
        return 0
    return _transition(state, "import", "dataset", [layout.config], out,
                       args.force)


def cmd_preprocess(args):
    from . import dataset
    cfg, layout, state = _load(args)
    state.require("preprocess", force=args.force)
    out = dataset.preprocess(cfg, layout, list_path=args.list)
    return _transition(state, "preprocess", "preprocessed",
                       [layout.config, layout.raw_list], out, args.force)


def cmd_train(args):
    from . import remote
    cfg, layout, state = _load(args)
    if args.execute:
        state.require("train", force=args.force)
    out = remote.train(cfg, layout, execute=args.execute,
                       stages=args.stages, skip_sync=args.skip_sync)
    if not args.execute:
        return 0
    return _transition(state, "train", "trained",
                       [layout.config, layout.trim_list], out, args.force)


def cmd_sweep(args):
    from . import evaluate
    cfg, layout, state = _load(args)
    state.require("sweep", force=args.force)
    out = evaluate.sweep(cfg, layout, args.s1, args.s2, device=args.device,
                         temperatures=args.temperatures, top_ks=args.top_k,
                         seeds=args.seeds)
    return _transition(state, "sweep", "swept", [layout.config], out,
                       args.force)


def cmd_audition(args):
    from . import evaluate
    cfg, layout, state = _load(args)
    state.require("audition", force=args.force)
    out = evaluate.audition(cfg, layout, args.label, args.s1, args.s2,
                            device=args.device,
                            temperature=args.temperature,
                            top_k=args.top_k, seed=args.seed)
    return _transition(state, "audition", "auditioned", [layout.config],
                       out, args.force)


def cmd_approve(args):
    cfg, layout, state = _load(args)
    rc = _transition(state, "approve", "approved", [layout.config], [],
                     args.force, note=args.note or "approved by ear")
    reg = _registry()
    reg["active"] = args.character
    _save_registry(reg)
    print(f"active character: {args.character} "
          f"(sori generate now uses it by default)")
    return rc


def cmd_generate(args):
    from . import evaluate
    name = args.character or _registry().get("active")
    if args.list or not name:
        print("characters:", ", ".join(list_characters()) or "(none)")
        print("active:", _registry().get("active"))
        return 0 if args.list else 2
    args.character = name
    if args.resident:
        from .resident import ensure_server, request
        ensure_server(port=args.port, idle_timeout_s=args.idle_timeout)
        try:
            resp = request({"character": name, "text": args.text,
                            "language": args.language,
                            # absolute: relative would resolve in
                            # the server's cwd
                            "output": str(Path(args.output).resolve()),
                            "device": args.device, "force": args.force},
                           port=args.port)
        except OSError as e:
            raise SoriError(f"resident server on port {args.port} "
                            f"stopped answering: {e}")
        if not resp.get("ok"):
            raise SoriError(f"resident server: {resp.get('error')}"
                            + (f"\n{resp['traceback']}"
                               if resp.get("traceback") else ""))
        missing = [k for k in ("output", "duration_s", "load_s",
                               "gen_s", "resident") if k not in resp]
        if missing:
            raise SoriError(f"resident server reply missing {missing}: "
                            f"{resp!r} (stale server from an older "
                            f"sori? stop it: sori serve --stop)")
        print(f"wrote {resp['output']} {resp['duration_s']}s "
              f"(load {resp['load_s']}s gen {resp['gen_s']}s"
              f"{', model already resident' if resp['resident'] else ''})")
        return 0
    cfg, layout, state = _load(args)
    state.require("generate", force=args.force)
    evaluate.generate(cfg, layout, args.text, args.language, args.output,
                      device=args.device)
    return 0


def cmd_serve(args):
    from .resident import serve, stop_server
    if args.stop:
        print("resident server stopped" if stop_server(port=args.port)
              else "no resident server answering on that port")
        return 0
    return serve(port=args.port, idle_timeout_s=args.idle_timeout)


def cmd_score(args):
    from . import evaluate
    evaluate.score_dir(args.dir, manifest_path=args.manifest,
                       sv_ckpt=args.sv_ckpt, out=args.out)
    return 0


def cmd_backup(args):
    from .audio import backup_create, backup_verify
    if args.action == "create":
        return backup_create(args.src, args.dst)
    return backup_verify(args.dir)


def cmd_benchmark(args):
    from . import evaluate
    cfg, layout, _ = _load(args)
    evaluate.benchmark(cfg, layout, threads=args.threads,
                       out_dir=args.out_dir, resident=args.resident,
                       device=args.device)
    return 0


def cmd_setup_pc(args):
    from .setup_env import setup_pc  # lazy: heavy/remote-machine only
    return setup_pc(args.base, execute=args.execute)


def cmd_doctor(args):
    """Environment check; never prints secret values."""
    checks = []

    def check(name, ok, hint=""):
        checks.append((name, bool(ok), hint))
        print(f"{'ok  ' if ok else 'FAIL'} {name}"
              + (f" -- {hint}" if hint and not ok else ""))

    check(f"python {sys.version.split()[0]}", sys.version_info >= (3, 10),
          "need Python >= 3.10")
    for tool in ("ffmpeg", "ffprobe", "git", "ssh", "scp"):
        found = shutil.which(tool)
        if not found and tool in ("ffmpeg", "ffprobe"):
            # training-PC layout: <base>/tools/ffmpeg/bin beside the repo
            for cand in (Path.cwd() / "tools" / "ffmpeg" / "bin",
                         Path.cwd().parent / "tools" / "ffmpeg" / "bin"):
                if (cand / f"{tool}.exe").is_file() or (cand / tool).is_file():
                    found = str(cand)
                    break
        check(tool, found, f"install {tool} and put on PATH")
    for mod in ("numpy", "scipy"):
        try:
            __import__(mod)
            check(f"python module {mod}", True)
        except ImportError:
            check(f"python module {mod}", False,
                  "pip install . (from the sori checkout)")
    for mod in ("librosa", "torch"):
        try:
            __import__(mod)
            check(f"optional module {mod}", True)
        except Exception:
            print(f"warn optional module {mod} missing/broken "
                  f"(metrics F0 / generation need it)")
    for mod, extra in (("yt_dlp", "import"), ("faster_whisper", "import"),
                       ("demucs", "import")):
        import importlib.util
        if importlib.util.find_spec(mod) is not None:
            check(f"optional module {mod}", True)
        else:
            print(f"warn optional module {mod} missing "
                  f"(sori[{extra}] extra; from a checkout: "
                  f"pip install '.[{extra}]')")
    # GPU / CUDA (training + sweep); absence is fine for CPU generation
    try:
        import torch
        if torch.cuda.is_available():
            check(f"CUDA GPU {torch.cuda.get_device_name(0)}", True)
        else:
            print("warn no CUDA GPU visible (training/sweep want one; "
                  "CPU generation still works). If this is the training "
                  "PC, torch may be a CPU build: reinstall from the "
                  "CUDA index, see docs/INSTALL.md")
    except Exception:
        print("warn torch missing/broken; GPU check skipped")
    smi = shutil.which("nvidia-smi")
    if smi:
        check("nvidia-smi", True)
    else:
        print("warn nvidia-smi not on PATH (no NVIDIA driver tools here)")
    if os.environ.get("FISH_REFERENCE_ID"):
        check("FISH_REFERENCE_ID set (value hidden)", True)
    else:
        print("warn FISH_REFERENCE_ID not set (only needed for "
              "sori capture; set in environment, never commit)")
    if args.character:
        try:
            cfg, layout = load_character(args.character)
            check(f"character {args.character} config valid", True)
            gdir = Path(cfg["paths"]["gptsovits_dir"]).expanduser()
            check("paths.gptsovits_dir exists", gdir.is_dir(),
                  f"edit character.yaml: {gdir}")
            if gdir.is_dir():
                pre = gdir / "GPT_SoVITS" / "pretrained_models"
                for sub in ("chinese-hubert-base",
                            "chinese-roberta-wwm-ext-large", "sv"):
                    check(f"pretrained {sub}", (pre / sub).is_dir(),
                          "run setup-pc / download pretrained models, "
                          "see docs/INSTALL.md")
            g = cfg["generation"]
            for key in ("s1_weights", "s2_weights"):
                w = layout.resolve(g[key])
                check(f"generation.{key} exists", w.is_file(),
                      f"train first or fix character.yaml: {w}")
            for lang in cfg["languages"]:
                ref = layout.resolve(cfg["references"][lang]["path"])
                check(f"reference {lang} exists", ref.is_file(), str(ref))
            host = cfg["hosts"]["train"]
            if host["kind"] == "ssh":
                check("hosts.train.host set", bool(host.get("host")),
                      "set SSH alias/hostname in character.yaml (local only)")
        except SoriError as e:
            check(f"character {args.character} config valid", False, str(e))
    failed = [c for c in checks if not c[1]]
    print("doctor:", "all required checks passed" if not failed
          else f"{len(failed)} required check(s) failed")
    return 1 if failed else 0


def _metrics_summary(layout):
    """One-line best-metrics summary from reports/, if any exist."""
    reports = layout.reports
    if not reports.is_dir():
        return None
    bits = []
    sweep = reports / "sweep.json"
    if sweep.is_file():
        try:
            data = json.loads(sweep.read_text(encoding="utf-8"))
            import math
            rows = [r for r in data.get("rows", [])
                    if isinstance(r, dict)
                    and isinstance(r.get("cosine"), (int, float))
                    and not isinstance(r.get("cosine"), bool)
                    and math.isfinite(r["cosine"])]
            if rows:
                best = max(rows, key=lambda r: r["cosine"])
                artic = best.get("articulation_error_pct")
                artic_s = (f" artic={artic:+.1f}%"
                           if isinstance(artic, (int, float))
                           and not isinstance(artic, bool)
                           and math.isfinite(artic) else "")
                rate = best.get("speech_rate_error_pct")
                rate_s = (f" rate={rate:+.1f}%"
                          if isinstance(rate, (int, float))
                          and not isinstance(rate, bool)
                          and math.isfinite(rate) else "")
                bits.append(f"sweep best cos={best['cosine']:.3f}"
                            f"{artic_s}{rate_s} "
                            f"({best.get('config', '?')})")
        except (ValueError, KeyError, AttributeError, TypeError,
                OSError):
            pass
    for f in sorted(reports.glob("*-metrics.json")):
        try:
            table = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(table, dict):
            continue
        for lang, m in table.items():
            cos = m.get("cosine_vs_original") if isinstance(m, dict) else None
            import math
            if isinstance(cos, (int, float)) \
                    and not isinstance(cos, bool) \
                    and math.isfinite(cos):
                bits.append(f"{f.stem} {lang} cos={cos:.3f}")
    return "; ".join(bits) or None


def cmd_status(args):
    names = [args.character] if args.character else list_characters()
    if not names:
        print("no characters yet; run: sori init-character <name>")
        return 0
    active = _registry().get("active")
    for name in names:
        try:
            layout = Layout(character_dir(name))
        except SoriError:
            if args.character:
                raise
            print(f"{name}: skipped (folder name is not a valid "
                  f"character name)")
            continue
        if args.character and not layout.root.is_dir():
            raise SoriError(
                f"no character {name!r} at {layout.root}. "
                f"Run: sori init-character {name}")
        s = State(layout).summary()
        mark = " (active)" if name == active else ""
        print(f"{name}{mark}: stage={s['stage'] or 'none'} "
              f"done={','.join(s['done']) or '-'} next: {s['next']}")
        summary = _metrics_summary(layout)
        if summary:
            print(f"  metrics: {summary}")
    return 0


# ------------------------------------------------------------------ parser
def build_parser():
    ap = argparse.ArgumentParser(
        prog="sori",
        description="Automated local voice-clone training. Flow: "
                    "init-character -> capture/import -> preprocess -> "
                    "train -> sweep -> audition -> approve -> generate")
    ap.add_argument("--version", action="version",
                    version=f"sori {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def char(p, required=True):
        p.add_argument("--character", required=required)
        p.add_argument("--force", action="store_true",
                       help="override stage-order check (recorded)")

    p = sub.add_parser("init-character", help="create character folder + config")
    p.add_argument("name")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init_character)

    p = sub.add_parser("capture", help="Fish TTS dataset from sentence list")
    char(p)
    p.add_argument("--sentences", help="default characters/<name>/sentences.txt")
    p.add_argument("--model", help="default from config capture.model")
    p.add_argument("--start-index", type=int, default=1)
    p.add_argument("--parallel", type=int)
    p.add_argument("--only", type=int, help="generate one clip (test)")
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("import", help="import supplied recordings/video")
    char(p)
    p.add_argument("--input", required=True,
                   help="local media file or URL supplied by the user")
    p.add_argument("--language", required=True)
    p.add_argument("--start-index", type=int, default=1001)
    p.add_argument("--vocal-isolation-cmd",
                   help="command template with {input} {output}")
    p.add_argument("--transcribe-cmd",
                   help="command template with {input}, transcript on stdout")
    p.add_argument("--separate", action="store_true",
                   help="Demucs vocal isolation (sori[import] extra)")
    p.add_argument("--transcribe", choices=["whisper"],
                   help="faster-whisper transcripts (sori[import] extra)")
    p.add_argument("--whisper-model", default="small")
    p.add_argument("--subtitles",
                   help=".srt/.vtt for subtitle-assisted segmentation "
                        "(cue text becomes the transcript)")
    p.add_argument("--diarize", action="store_true",
                   help="cluster clips by speaker and keep one speaker "
                        "(rejected clips move to import-work/rejected/)")
    p.add_argument("--speakers", type=int, default=0,
                   help="diarize: expected speaker count (0 = auto)")
    p.add_argument("--keep-speaker", default="largest",
                   help="diarize: 'largest' (most speech) or speaker "
                        "rank 0, 1, ... by total duration")
    p.add_argument("--diarize-threshold", type=float, default=0.80,
                   help="diarize auto mode: merge similarity threshold")
    p.add_argument("--segment-min-s", type=float, default=3.0,
                   help="minimum clip length seconds (default 3)")
    p.add_argument("--segment-max-s", type=float, default=8.0,
                   help="maximum clip length seconds (default 8)")
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("preprocess", help="silence-trim derived dataset")
    char(p)
    p.add_argument("--list", help="train list (default data/raw/train.list)")
    p.set_defaults(fn=cmd_preprocess)

    p = sub.add_parser("train", help="GPT-SoVITS fine-tune (dry-run default)")
    char(p)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--skip-sync", action="store_true",
                   help="remote: code/data already on PC")
    p.add_argument("stages", nargs="*",
                   help="subset of prepare preprocess s2 s1 audition")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("sweep", help="parameter grid + metrics + Pareto")
    char(p)
    p.add_argument("--s1", nargs="+", required=True)
    p.add_argument("--s2", nargs="+", required=True)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--temperatures", nargs="+", type=float,
                   default=[0.6, 0.8, 1.0])
    p.add_argument("--top-k", nargs="+", type=int, default=[5, 15])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123])
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("audition", help="fixed-sentence renders + metrics")
    char(p)
    p.add_argument("--label", required=True)
    p.add_argument("--s1", required=True)
    p.add_argument("--s2", required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--seed", type=int)
    p.set_defaults(fn=cmd_audition)

    p = sub.add_parser("approve", help="approve by ear; set active character")
    char(p)
    p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_approve)

    p = sub.add_parser("generate", help="daily local generation")
    p.add_argument("--character", help="default: active character")
    p.add_argument("--list", action="store_true")
    p.add_argument("--language", default="ko")
    p.add_argument("--text")
    p.add_argument("--output", default="out.wav")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--force", action="store_true",
                   help="generate before approval (recorded nowhere; "
                        "audition use)")
    p.add_argument("--resident", action="store_true",
                   help="use resident server (model stays loaded; "
                        "started automatically if needed)")
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--idle-timeout", type=int, default=900,
                   help="resident server idle exit seconds (0=never)")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("serve", help="resident generation server (foreground)")
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--idle-timeout", type=int, default=900,
                   help="exit after N idle seconds (0=never)")
    p.add_argument("--stop", action="store_true",
                   help="ask the running resident server to exit")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("score", help="score WAVs vs originals -> JSON")
    p.add_argument("--dir", required=True)
    p.add_argument("--manifest")
    p.add_argument("--sv-ckpt")
    p.add_argument("--out", default="scores.json")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("backup", help="checksum backup create/verify")
    bsub = p.add_subparsers(dest="action", required=True)
    c = bsub.add_parser("create")
    c.add_argument("--src", required=True)
    c.add_argument("--dst", required=True)
    v = bsub.add_parser("verify")
    v.add_argument("--dir", required=True)
    p.set_defaults(fn=cmd_backup)

    p = sub.add_parser("benchmark", help="generation benchmark")
    char(p)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-dir", default="benchmark-out")
    p.add_argument("--resident", action="store_true",
                   help="render twice via resident engine; second call "
                        "shows reload cost saved")
    p.add_argument("--device", choices=["cpu", "cuda"],
                   help="default: character config generation.device")
    p.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("setup-pc", help="training PC environment (dry-run)")
    p.add_argument("--base", required=True)
    p.add_argument("--execute", action="store_true")
    p.set_defaults(fn=cmd_setup_pc)

    p = sub.add_parser("doctor", help="environment/config check")
    p.add_argument("--character")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("status", help="stage + next step per character")
    p.add_argument("--character")
    p.set_defaults(fn=cmd_status)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "command", None) == "generate" and not args.list \
            and not args.text:
        print("error: --text required (or --list)", file=sys.stderr)
        return 2
    try:
        return args.fn(args)
    except SoriError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 2
    except OSError as e:
        # unwritable workspace, vanished file, full disk: a clean
        # message, not a traceback (fresh installs hit these first)
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
