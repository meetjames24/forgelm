"""Typer CLI (`lab`) covering service control and all LAB workflows."""

from __future__ import annotations

import json
import subprocess
from typing import Optional

from rich.console import Console
from rich.table import Table
import typer

from lab.config import ROOT_DIR
from lab.secrets import KNOWN_SECRETS, delete_keychain_secret, secret_inventory, set_keychain_secret
from lab.status import collect_status

app = typer.Typer(help="LAB: Personal model-training control plane CLI", no_args_is_help=True)
secrets_app = typer.Typer(help="Manage API keys in macOS Keychain + .env")
models_app = typer.Typer(help="Sync, browse, estimate, and pull trainable models")
datasets_app = typer.Typer(help="Search, import, convert, and audit datasets")
recipes_app = typer.Typer(help="Create, edit, and inspect versioned training recipes")
jobs_app = typer.Typer(help="Launch, monitor, resume, and cancel training jobs")
cloud_app = typer.Typer(help="SkyPilot cloud GPU dry-run cost estimator, budget cap, and confirm gates")
evals_app = typer.Typer(help="Run benchmark suites (quick, full, medical, behavior, speed) & leaderboard")
arena_app = typer.Typer(help="Blind A/B chat Arena with persistent Elo ratings")
export_app = typer.Typer(help="Quantize (GGUF/MLX/AWQ), merge, and export to LM Studio, Ollama, OpenAI, or HF")
settings_app = typer.Typer(help="View and update LAB guardrails, budget caps, and runtime settings")
app.add_typer(secrets_app, name="secrets")
app.add_typer(models_app, name="models")
app.add_typer(datasets_app, name="datasets")
app.add_typer(recipes_app, name="recipes")
app.add_typer(jobs_app, name="jobs")
app.add_typer(cloud_app, name="cloud")
app.add_typer(evals_app, name="evals")
app.add_typer(arena_app, name="arena")
app.add_typer(export_app, name="export")
app.add_typer(settings_app, name="settings")

console = Console()


@app.command("up")
def cmd_up() -> None:
    """Start Docker (Redis + MLflow), FastAPI, RQ worker, and Next.js on :3333."""
    ctl = ROOT_DIR / "scripts" / "lab-ctl.sh"
    raise typer.Exit(subprocess.call([str(ctl), "up"]))


@app.command("down")
def cmd_down() -> None:
    """Stop Next.js, FastAPI, RQ worker, and Docker containers."""
    ctl = ROOT_DIR / "scripts" / "lab-ctl.sh"
    raise typer.Exit(subprocess.call([str(ctl), "down"]))


@app.command("status")
def cmd_status(as_json: bool = typer.Option(False, "--json", help="Output raw JSON")) -> None:
    """Show live status of every LAB service, compute target, and resource budget."""
    data = collect_status(include_self_http=True)
    if as_json:
        console.print_json(json.dumps(data))
        if not data["ok"]:
            raise typer.Exit(1)
        return

    svc_table = Table(title="LAB Services", show_header=True, header_style="bold cyan")
    svc_table.add_column("Service")
    svc_table.add_column("Status")
    svc_table.add_column("Details")

    for name, info in data["services"].items():
        st = info["status"]
        badge = "[bold green]UP[/bold green]" if st == "up" else "[bold red]DOWN[/bold red]"
        detail = info.get("url") or info.get("path") or ""
        if name == "rq_worker":
            detail = f"workers={info.get('workers', 0)}"
        elif "latency_ms" in info:
            detail = f"{detail} ({info['latency_ms']} ms)"
        if info.get("error"):
            detail = f"{detail} [{info['error']}]"
        svc_table.add_row(name, badge, detail)

    console.print(svc_table)

    hw = data["hardware"]
    b = data["budget"]
    c = data["counts"]
    console.print(
        f"[bold]Hardware:[/bold] {hw['system']} {hw['arch']} · RAM {hw['ram_available_gb']}/{hw['ram_total_gb']} GiB avail · "
        f"Free disk [cyan]{hw['free_disk_gb']} GiB[/cyan] (floor {hw['min_free_disk_gb']} GiB)"
    )
    console.print(
        f"[bold]Cloud Budget:[/bold] ${b['spent_usd']:.2f} / ${b['monthly_cap_usd']:.2f} "
        f"([green]${b['remaining_usd']:.2f} left[/green])"
    )
    console.print(
        f"[bold]Registry & State:[/bold] {c['models']} models · {c['model_versions']} versions · "
        f"{c['datasets']} datasets · {c['recipes']} recipes · {c['jobs']} jobs · {c['eval_runs']} evals"
    )

    if not data["ok"]:
        raise typer.Exit(1)


@secrets_app.command("list")
def cmd_secrets_list() -> None:
    """List secret configuration status (never prints raw secret values)."""
    table = Table(title="LAB Secrets (Keychain + .env)")
    table.add_column("Key")
    table.add_column("Configured")
    table.add_column("Source")
    table.add_column("Preview")
    for row in secret_inventory():
        table.add_row(
            str(row["key"]),
            "[green]yes[/green]" if row["configured"] else "[yellow]no[/yellow]",
            str(row["source"]),
            str(row["masked"] or "-"),
        )
    console.print(table)


@secrets_app.command("set")
def cmd_secrets_set(
    key: str = typer.Argument(..., help=f"One of: {', '.join(KNOWN_SECRETS)}"),
    value: Optional[str] = typer.Option(None, "--value", prompt=True, hide_input=True),
) -> None:
    """Store a secret securely in macOS Keychain."""
    if key not in KNOWN_SECRETS:
        console.print(f"[red]Unknown key {key}. Known: {', '.join(KNOWN_SECRETS)}[/red]")
        raise typer.Exit(1)
    assert value is not None
    if set_keychain_secret(key, value.strip()):
        console.print(f"[green]Stored {key} in macOS Keychain.[/green]")
    else:
        console.print(f"[red]Failed storing {key} in macOS Keychain.[/red]")
        raise typer.Exit(1)


@secrets_app.command("delete")
def cmd_secrets_delete(key: str) -> None:
    """Remove a secret from macOS Keychain."""
    if delete_keychain_secret(key):
        console.print(f"[green]Removed {key} from macOS Keychain.[/green]")
    else:
        console.print(f"[yellow]{key} not found in macOS Keychain.[/yellow]")


@models_app.command("sync")
def cmd_models_sync(limit: int = typer.Option(220, "--limit")) -> None:
    """Sync trainable models dynamically from engine support maps + Hugging Face Hub."""
    from lab.registry import sync_registry

    res = sync_registry(limit_global=limit)
    console.print(
        f"[green]Synced {res['synced_count']} trainable models[/green] "
        f"({res['starters_count']} starters) · arch counts={res['architecture_map']}"
    )


@models_app.command("list")
def cmd_models_list(
    query: Optional[str] = typer.Option(None, "--query", "-q"),
    starter: bool = typer.Option(False, "--starter"),
    fits_mac: bool = typer.Option(False, "--fits-mac"),
    commercial_ok: bool = typer.Option(False, "--commercial-ok"),
    engine_filter: Optional[str] = typer.Option(None, "--engine"),
    limit: int = typer.Option(25, "--limit"),
) -> None:
    """List trainable models from the synced local registry."""
    from sqlmodel import col, select
    from lab.db import init_db, session_scope
    from lab.models import Model

    init_db()
    with session_scope() as session:
        stmt = select(Model)
        if query:
            stmt = stmt.where(col(Model.id).ilike(f"%{query}%"))
        if starter:
            stmt = stmt.where(Model.is_starter == True)  # noqa: E712
        if fits_mac:
            stmt = stmt.where(Model.fits_mac == True)  # noqa: E712
        if commercial_ok:
            stmt = stmt.where(Model.commercial_ok == True)  # noqa: E712
        if engine_filter:
            stmt = stmt.where(col(Model.supported_engines_json).ilike(f'%"{engine_filter}"%'))
        rows = list(session.exec(stmt.order_by(col(Model.downloads).desc()).limit(limit)).all())

    t = Table(title=f"Trainable Models ({len(rows)} shown)")
    t.add_column("ID")
    t.add_column("Params")
    t.add_column("License")
    t.add_column("Fits Mac")
    t.add_column("Cheapest Cloud")
    t.add_column("Status")
    for m in rows:
        fits = json.loads(m.fits_targets_json or "{}")
        mac = fits.get("local_mlx", {})
        cloud = fits.get("cloud_skypilot", {})
        mac_str = ",".join(mac.get("methods", [])[:3]) if mac.get("fits_train") else "infer/no"
        cloud_str = f"{cloud.get('sku', '?')} ${cloud.get('usd_hr', 0):.2f}/h"
        t.add_row(
            m.id,
            f"{m.params_b:.2f}B",
            m.license + (" 🔒" if m.gated else ""),
            mac_str,
            cloud_str,
            m.pulled_status,
        )
    console.print(t)


@models_app.command("pull")
def cmd_models_pull(
    model_id: str = typer.Argument(..., help="Hugging Face model repo ID"),
    wait: bool = typer.Option(True, "--wait/--async", help="Wait for pull completion"),
) -> None:
    """Pull a trainable model from Hugging Face into the shared local cache."""
    import time
    from lab.db import session_scope
    from lab.models import Job
    from lab.registry import start_pull_job

    try:
        job = start_pull_job(model_id)
    except PermissionError as exc:
        console.print(f"[bold yellow]Gated Model Notice:[/bold yellow] {exc}")
        raise typer.Exit(1)
    console.print(f"Queued pull job [cyan]{job.id}[/cyan] for [bold]{model_id}[/bold]")
    if not wait:
        return
    while True:
        with session_scope() as s:
            j = s.get(Job, job.id)
        if not j:
            break
        pct = int((j.progress or 0.0) * 100)
        console.print(f"  status={j.status} progress={pct}% ({j.current_step}/{j.total_steps})", end="\r")
        if j.status in ("completed", "failed", "cancelled"):
            console.print()
            if j.status == "completed":
                console.print(f"[bold green]Pulled {model_id} -> version {j.output_version_id}[/bold green]")
                return
            console.print(f"[bold red]Pull {j.status}: {j.error_message}[/bold red]")
            raise typer.Exit(1)
        time.sleep(1.0)


@datasets_app.command("search")
def cmd_datasets_search(query: str = typer.Argument(...), limit: int = 15) -> None:
    """Search Hugging Face Hub datasets."""
    from lab.datasets_pipeline import search_hf_datasets

    rows = search_hf_datasets(query=query, limit=limit)
    t = Table(title=f"HF Datasets matching '{query}'")
    t.add_column("Repo ID")
    t.add_column("Downloads")
    t.add_column("Gated")
    for r in rows:
        t.add_row(str(r["id"]), f"{r['downloads']:,}", "yes" if r["gated"] else "no")
    console.print(t)


@datasets_app.command("list")
def cmd_datasets_list() -> None:
    """List local imported datasets with validation & contamination status."""
    from sqlmodel import col, select
    from lab.db import init_db, session_scope
    from lab.models import Dataset

    init_db()
    with session_scope() as s:
        rows = list(s.exec(select(Dataset).order_by(col(Dataset.created_at).desc())).all())
    t = Table(title=f"LAB Datasets ({len(rows)})")
    t.add_column("ID")
    t.add_column("Name")
    t.add_column("Format")
    t.add_column("Train/Val")
    t.add_column("Tokens")
    t.add_column("PII")
    t.add_column("Contam")
    for d in rows:
        ts = json.loads(d.token_stats_json or "{}")
        status_str = (
            f"[red]BLOCKED ({d.contamination_max_overlap:.1%})[/red]"
            if d.contamination_blocked and not d.contamination_override
            else f"[green]{d.contamination_max_overlap:.1%}[/green]"
        )
        t.add_row(
            d.id,
            d.name,
            d.format,
            f"{d.train_rows}/{d.val_rows}",
            f"{ts.get('total_tokens', 0):,}",
            str(d.pii_flagged_count),
            status_str,
        )
    console.print(t)


@datasets_app.command("import-hf")
def cmd_datasets_import_hf(
    repo_id: str = typer.Argument(...),
    split: str = typer.Option("train", "--split"),
    subset: Optional[str] = typer.Option(None, "--subset"),
    max_rows: int = typer.Option(600, "--max-rows"),
    target_format: Optional[str] = typer.Option(None, "--format"),
    tokenizer_id: str = typer.Option("HuggingFaceTB/SmolLM2-135M", "--tokenizer"),
) -> None:
    """Import a dataset from Hugging Face with validation & contamination report."""
    from lab.datasets_pipeline import import_hf_dataset

    ds = import_hf_dataset(
        repo_id=repo_id,
        split=split,
        subset=subset,
        max_rows=max_rows,
        target_format=target_format,
        tokenizer_id=tokenizer_id,
    )
    console.print(
        f"[green]Imported HF dataset[/green] [bold]{ds.id}[/bold] ({ds.name}) · "
        f"format={ds.format} · train={ds.train_rows} val={ds.val_rows} · "
        f"dups={ds.duplicate_count} malformed={ds.malformed_count} pii={ds.pii_flagged_count} · "
        f"max_contam={ds.contamination_max_overlap:.2%} (blocked={ds.contamination_blocked})"
    )


@datasets_app.command("import-local")
def cmd_datasets_import_local(
    path: str = typer.Argument(..., help="Local file or folder (jsonl, csv, txt, md, pdf)"),
    name: Optional[str] = typer.Option(None, "--name"),
    target_format: Optional[str] = typer.Option(None, "--format"),
    tokenizer_id: str = typer.Option("HuggingFaceTB/SmolLM2-135M", "--tokenizer"),
) -> None:
    """Import a local file or folder with auto-conversion and full validation report."""
    from lab.datasets_pipeline import import_local_path

    ds = import_local_path(
        path_str=path,
        name=name,
        target_format=target_format,
        tokenizer_id=tokenizer_id,
    )
    console.print(
        f"[green]Imported local dataset[/green] [bold]{ds.id}[/bold] ({ds.name}) · "
        f"format={ds.format} · train={ds.train_rows} val={ds.val_rows} · "
        f"dups={ds.duplicate_count} malformed={ds.malformed_count} pii={ds.pii_flagged_count} · "
        f"max_contam={ds.contamination_max_overlap:.2%} (blocked={ds.contamination_blocked})"
    )


@datasets_app.command("convert")
def cmd_datasets_convert(
    dataset_id: str = typer.Argument(...),
    to_format: str = typer.Option(..., "--to", help="raw_text|alpaca|sharegpt|chatml|preference|grpo"),
) -> None:
    """Convert an existing dataset into another training format."""
    from lab.datasets_pipeline import convert_existing_dataset

    ds = convert_existing_dataset(dataset_id=dataset_id, target_format=to_format)
    console.print(f"[green]Converted -> {ds.id} ({ds.format}, {ds.row_count} rows)[/green]")


@datasets_app.command("override-contamination")
def cmd_datasets_override(dataset_id: str = typer.Argument(...)) -> None:
    """Explicitly override a benchmark contamination block for a dataset."""
    from lab.datasets_pipeline import set_contamination_override

    ds = set_contamination_override(dataset_id=dataset_id, override=True)
    console.print(f"[yellow]Contamination block overridden for {ds.id} ({ds.name}).[/yellow]")


@recipes_app.command("create")
def cmd_recipes_create(
    name: str = typer.Option(..., "--name"),
    recipe_type: str = typer.Option("sft", "--type", help="pretrain|cpt|sft|preference|grpo|distill|merge"),
    sub_method: str = typer.Option("lora", "--method", help="full|lora|qlora|dpo|orpo|kto|simpo|grpo"),
    model_id: Optional[str] = typer.Option(None, "--model"),
    dataset_id: Optional[str] = typer.Option(None, "--dataset"),
    compute_target: str = typer.Option("local-mlx", "--target"),
    engine_override: Optional[str] = typer.Option(None, "--engine-override"),
    max_steps: int = typer.Option(30, "--steps"),
    batch_size: int = typer.Option(2, "--batch-size"),
    learning_rate: float = typer.Option(2e-4, "--lr"),
    size_preset: str = typer.Option("10M", "--size-preset"),
    custom_tokenizer: bool = typer.Option(True, "--custom-tokenizer/--hf-tokenizer"),
) -> None:
    """Create a versioned YAML recipe with automatic engine selection."""
    from lab.recipes import create_recipe

    hp: dict[str, object] = {
        "max_steps": max_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
    }
    if recipe_type == "pretrain":
        hp["size_preset"] = size_preset
        hp["custom_tokenizer"] = custom_tokenizer
    rec = create_recipe(
        name=name,
        recipe_type=recipe_type,
        sub_method=sub_method,
        model_id=model_id,
        dataset_id=dataset_id,
        compute_target=compute_target,
        engine_override=engine_override,
        hyperparams=hp,
    )
    console.print(
        f"[green]Created recipe[/green] [bold]{rec.id}[/bold] ({rec.name} v{rec.version}) · "
        f"auto_engine=[cyan]{rec.auto_engine}[/cyan] effective=[cyan]{rec.engine_override or rec.auto_engine}[/cyan]"
    )


@recipes_app.command("list")
def cmd_recipes_list() -> None:
    """List saved versioned recipes."""
    from sqlmodel import col, select
    from lab.db import init_db, session_scope
    from lab.models import Recipe

    init_db()
    with session_scope() as s:
        rows = list(s.exec(select(Recipe).order_by(col(Recipe.updated_at).desc())).all())
    t = Table(title=f"LAB Recipes ({len(rows)})")
    t.add_column("ID")
    t.add_column("Name")
    t.add_column("Ver")
    t.add_column("Type/Method")
    t.add_column("Engine")
    t.add_column("Target")
    for r in rows:
        t.add_row(
            r.id,
            r.name,
            f"v{r.version}",
            f"{r.recipe_type}/{r.sub_method}",
            r.engine_override or f"{r.auto_engine} (auto)",
            r.compute_target,
        )
    console.print(t)


@jobs_app.command("launch")
def cmd_jobs_launch(
    recipe_id: str = typer.Argument(...),
    confirm_token: Optional[str] = typer.Option(None, "--confirm-token"),
    wait: bool = typer.Option(True, "--wait/--async"),
) -> None:
    """Launch a training job from a recipe ID and optionally stream progress."""
    import time
    from lab.db import session_scope
    from lab.models import Job
    from lab.training import launch_recipe_job

    job = launch_recipe_job(recipe_id=recipe_id, confirm_token=confirm_token)
    if job.status == "awaiting_confirm":
        console.print(
            f"[bold yellow]Cloud Confirmation Required:[/bold yellow] job={job.id} "
            f"gpu={job.gpu_type} est=${job.estimated_cost_usd:.2f} ({job.estimated_hours:.2f}h) · "
            f"confirm_token=[cyan]{job.confirm_token}[/cyan]"
        )
        return
    console.print(f"Launched job [cyan]{job.id}[/cyan] ({job.name}) on [bold]{job.engine}[/bold]")
    if not wait:
        return
    last_step = -1
    while True:
        with session_scope() as s:
            j = s.get(Job, job.id)
        if not j:
            break
        if j.current_step != last_step:
            last_step = j.current_step
            m = json.loads(j.latest_metrics_json or "{}")
            console.print(
                f"  [{j.status}] step {j.current_step}/{j.total_steps} "
                f"loss={m.get('loss','-')} val={m.get('val_loss','-')} "
                f"lr={m.get('lr','-')} gnorm={m.get('grad_norm','-')} tok/s={m.get('tokens_per_sec','-')}"
            )
        if j.status in ("completed", "failed", "cancelled"):
            if j.status == "completed":
                console.print(
                    f"[bold green]Completed {j.id}[/bold green] -> ModelVersion=[cyan]{j.output_version_id}[/cyan] "
                    f"MLflow=[magenta]{j.mlflow_run_id}[/magenta]"
                )
                return
            console.print(f"[bold red]Job {j.status}: {j.error_message}[/bold red]")
            raise typer.Exit(1)
        time.sleep(1.5)


@jobs_app.command("list")
def cmd_jobs_list() -> None:
    """List jobs with status, step progress, and output ModelVersion."""
    from sqlmodel import col, select
    from lab.db import init_db, session_scope
    from lab.models import Job

    init_db()
    with session_scope() as s:
        rows = list(s.exec(select(Job).order_by(col(Job.created_at).desc()).limit(30)).all())
    t = Table(title="LAB Jobs")
    t.add_column("ID")
    t.add_column("Name")
    t.add_column("Engine")
    t.add_column("Status")
    t.add_column("Step")
    t.add_column("Output Version")
    for j in rows:
        t.add_row(
            j.id,
            j.name,
            j.engine,
            j.status,
            f"{j.current_step}/{j.total_steps}",
            str(j.output_version_id or "-"),
        )
    console.print(t)


@jobs_app.command("cancel")
def cmd_jobs_cancel(job_id: str = typer.Argument(...)) -> None:
    """Cancel a running or queued job."""
    from lab.training import cancel_job

    j = cancel_job(job_id)
    console.print(f"[yellow]Cancelled {j.id}[/yellow]")


@jobs_app.command("resume")
def cmd_jobs_resume(job_id: str = typer.Argument(...)) -> None:
    """Resume a job from its latest saved checkpoint."""
    from lab.training import resume_job

    j = resume_job(job_id)
    console.print(f"[green]Resumed {job_id} -> new job {j.id} starting at step {j.current_step + 1}[/green]")


@app.command("generate")
def cmd_generate(
    version_id: str = typer.Argument(..., help="ModelVersion ID (mv_...)"),
    prompt: str = typer.Argument(..., help="Input prompt"),
    max_tokens: int = typer.Option(64, "--max-tokens"),
) -> None:
    """Generate text from any pulled, fine-tuned, or scratch-pretrained ModelVersion."""
    from lab.training import generate_from_version

    res = generate_from_version(version_id=version_id, prompt=prompt, max_tokens=max_tokens)
    console.print(f"[bold cyan]{res['model_name']}[/bold cyan] ({res['latency_ms']} ms):\n{res['response']}")


@cloud_app.command("dry-run")
def cmd_cloud_dry_run(
    model_id: str = typer.Option("meta-llama/Llama-3.1-8B", "--model"),
    params_b: float = typer.Option(8.0, "--params-b"),
    sub_method: str = typer.Option("qlora", "--method"),
    max_steps: int = typer.Option(500, "--steps"),
    dataset_tokens: int = typer.Option(2_000_000, "--tokens"),
    spot: bool = typer.Option(True, "--spot/--on-demand"),
) -> None:
    """Dry-run SkyPilot GPU selection, estimated hours, estimated $, budget left, and Task YAML validation."""
    from lab.cloud import dry_run_cloud_estimate

    est = dry_run_cloud_estimate(
        model_id=model_id,
        params_b=params_b,
        sub_method=sub_method,
        max_steps=max_steps,
        dataset_tokens=dataset_tokens,
        spot=spot,
    )
    gpu = est["gpu"]
    b = est["budget"]
    console.print(
        f"[bold cyan]SkyPilot Cloud Dry-Run ({est['model_id']} · {est['params_b']}B {est['sub_method'].upper()}):[/bold cyan]\n"
        f"  Engine: [bold]{est['engine']}[/bold] · Required VRAM: {est['required_vram_gb']} GiB\n"
        f"  Cheapest Fitting GPU: [bold green]{gpu['sku']}[/bold green] ({gpu['label']} via {gpu['provider']}, spot={est['spot']})\n"
        f"  Estimated Runtime: [bold]{est['estimated_hours']:.2f} hrs[/bold] @ ${est['hourly_rate_usd']:.2f}/hr\n"
        f"  Estimated Cost: [bold yellow]${est['estimated_usd']:.4f}[/bold yellow]\n"
        f"  Monthly Budget: ${b['spent_usd']:.2f} spent / ${b['monthly_cap_usd']:.2f} cap -> "
        f"[bold green]${b['remaining_usd']:.2f} left[/bold green] (within_budget={est['within_budget']})\n"
        f"  Autostop: {est['autostop_minutes']} min idle (`--down`) · Spot Checkpoint Recovery: enabled\n"
        f"  SkyPilot SDK Task Validation: [cyan]{est['skypilot_validation']}[/cyan]"
    )


@cloud_app.command("smoke-preview")
def cmd_cloud_smoke_preview() -> None:
    """Stage the 15-min cheapest-GPU smoke job in `awaiting_confirm` state (requires explicit approval to launch)."""
    from lab.cloud import prepare_smoke_job_preview

    res = prepare_smoke_job_preview()
    console.print(
        f"[bold yellow]Staged 15-min Smoke Job (NOT launched — awaits explicit approval):[/bold yellow]\n"
        f"  Job ID: [cyan]{res['job_id']}[/cyan] · Status: {res['status']}\n"
        f"  GPU: {res['gpu']['sku']} (${res['gpu']['usd_hr']:.2f}/hr) · Est: {res['estimated_hours']}h = "
        f"[bold]${res['estimated_usd']:.4f}[/bold] (Budget left: ${res['budget']['remaining_usd']:.2f})\n"
        f"  Confirm Token: [magenta]{res['confirm_token']}[/magenta]"
    )


@cloud_app.command("confirm")
def cmd_cloud_confirm(
    job_id: str = typer.Argument(...),
    confirm_token: str = typer.Option(..., "--token"),
) -> None:
    """Explicitly confirm and launch an awaiting_confirm cloud job."""
    from lab.cloud import confirm_and_enqueue_cloud_job

    j = confirm_and_enqueue_cloud_job(job_id=job_id, confirm_token=confirm_token)
    console.print(f"[green]Confirmed and queued SkyPilot cloud job {j.id}[/green]")


@evals_app.command("run")
def cmd_evals_run(
    version_id: str = typer.Argument(..., help="ModelVersion ID (mv_...)"),
    suite: str = typer.Option("quick", "--suite", help="quick|full|medical|behavior|speed"),
    limit_samples: int = typer.Option(100, "--limit"),
    use_harness: bool = typer.Option(True, "--harness/--fast"),
    wait: bool = typer.Option(True, "--wait/--async"),
) -> None:
    """Run an evaluation suite against a ModelVersion and diff against its parent."""
    import time
    from lab.db import session_scope
    from lab.evals import enqueue_eval_run
    from lab.models import EvalRun, Job

    ev, job = enqueue_eval_run(
        model_version_id=version_id,
        suite=suite,
        limit_samples=limit_samples,
        use_harness=use_harness,
    )
    console.print(f"Queued eval [cyan]{ev.id}[/cyan] (suite=[bold]{suite}[/bold], job={job.id})")
    if not wait:
        return
    while True:
        with session_scope() as s:
            j = s.get(Job, job.id)
            e = s.get(EvalRun, ev.id)
        if not j or not e:
            break
        if j.status in ("completed", "failed", "cancelled"):
            if j.status == "completed":
                scores = json.loads(e.scores_json or "{}")
                deltas = json.loads(e.parent_deltas_json or "{}")
                flag = "[bold red]REGRESSION >2pt![/bold red]" if e.regression_flagged else "[green]OK[/green]"
                console.print(
                    f"[bold green]Eval {e.id} completed[/bold green] · agg={e.aggregate_score:.2f} · "
                    f"scores={scores} · parent_deltas={deltas} · {flag}"
                )
                return
            console.print(f"[bold red]Eval failed: {j.error_message}[/bold red]")
            raise typer.Exit(1)
        time.sleep(1.5)


@evals_app.command("leaderboard")
def cmd_evals_leaderboard(suite: Optional[str] = typer.Option(None, "--suite")) -> None:
    """Display the local leaderboard with parent deltas and >2-point regression flags."""
    from lab.evals import build_leaderboard

    rows = build_leaderboard(suite=suite)
    t = Table(title="LAB Evaluation Leaderboard")
    t.add_column("Version")
    t.add_column("Stage")
    t.add_column("Suite")
    t.add_column("Aggregate")
    t.add_column("Benchmark Scores")
    t.add_column("Parent Deltas")
    t.add_column("Alert")
    t.add_column("Elo")

    for r in rows:
        sc = ", ".join(f"{k}:{v:.1f}" for k, v in r["scores"].items())
        dl = ", ".join(f"{k}:{v:+.1f}" for k, v in r["parent_deltas"].items()) or "-"
        alert = "[bold red]>2pt DROP[/bold red]" if r["regression_flagged"] else "[green]PASS[/green]"
        t.add_row(
            f"{r['model_name']} ({r['model_version_id']})",
            f"{r['stage']}/{r['quant_format']}",
            r["suite"],
            f"{r['aggregate_score']:.2f}",
            sc,
            dl,
            alert,
            str(r["elo_rating"]),
        )
    console.print(t)


@arena_app.command("standings")
def cmd_arena_standings() -> None:
    """Show Arena Elo standings across all ModelVersions."""
    from lab.arena import elo_standings

    rows = elo_standings()
    t = Table(title="LAB Blind Arena Elo Standings")
    t.add_column("ModelVersion")
    t.add_column("Stage")
    t.add_column("Elo")
    t.add_column("W / L / T")
    for r in rows:
        t.add_row(
            f"{r['name']} ({r['id']})",
            f"{r['stage']}/{r['quant_format']}",
            f"{r['elo_rating']:.1f}",
            f"{r['wins']} / {r['losses']} / {r['ties']}",
        )
    console.print(t)


@export_app.command("quantize")
def cmd_export_quantize(
    version_id: str = typer.Argument(...),
    quant_format: str = typer.Option("gguf-Q4_K_M", "--format", help="gguf-Q4_K_M|gguf-Q5_K_M|gguf-Q8_0|mlx-4bit|mlx-8bit|awq-4bit"),
    auto_eval: bool = typer.Option(True, "--auto-eval/--no-eval"),
    wait: bool = typer.Option(True, "--wait/--async"),
) -> None:
    """Quantize a ModelVersion and automatically re-run speed + quick evals."""
    import time
    from lab.db import session_scope
    from lab.models import Job
    from lab.surgery import enqueue_quantize_job

    job = enqueue_quantize_job(version_id=version_id, quant_format=quant_format, auto_eval=auto_eval)
    console.print(f"Queued quantize job [cyan]{job.id}[/cyan] ({quant_format})")
    if not wait:
        return
    while True:
        with session_scope() as s:
            j = s.get(Job, job.id)
        if not j:
            break
        if j.status in ("completed", "failed", "cancelled"):
            if j.status == "completed":
                console.print(f"[bold green]Quantized -> ModelVersion {j.output_version_id} ({quant_format})[/bold green]")
                return
            console.print(f"[bold red]Quantize failed: {j.error_message}[/bold red]")
            raise typer.Exit(1)
        time.sleep(1.5)


@export_app.command("lmstudio")
def cmd_export_lmstudio(
    version_id: str = typer.Argument(...),
    load_now: bool = typer.Option(True, "--load/--no-load"),
    chat_prompt: Optional[str] = typer.Option(None, "--chat"),
) -> None:
    """Export a ModelVersion into ~/.lmstudio/models, optionally load it via `lms`, and chat."""
    from lab.surgery import chat_via_lmstudio, export_to_lmstudio

    res = export_to_lmstudio(version_id=version_id, load_now=load_now)
    console.print(
        f"[green]Exported to LM Studio:[/green] {res['lmstudio_path']}\n"
        f"  key=[cyan]{res['model_key']}[/cyan] identifier=[cyan]{res['identifier']}[/cyan] loaded={res['loaded']}"
    )
    if chat_prompt and res["loaded"]:
        reply = chat_via_lmstudio(identifier=res["identifier"], prompt=chat_prompt)
        console.print(f"[bold magenta]LM Studio Chat ({reply['model']}):[/bold magenta]\n{reply['reply']}")


@export_app.command("ollama")
def cmd_export_ollama(version_id: str = typer.Argument(...), tag: Optional[str] = typer.Option(None, "--tag")) -> None:
    """Write an Ollama Modelfile (and register if local Ollama server is running)."""
    from lab.surgery import export_to_ollama

    res = export_to_ollama(version_id=version_id, register_tag=tag)
    console.print(f"[green]Wrote Ollama Modelfile:[/green] {res['modelfile']} (tag={res['tag']}, registered={res['registered']})")


@export_app.command("hf-prepare")
def cmd_export_hf_prepare(version_id: str = typer.Argument(...), repo_id: str = typer.Argument(...)) -> None:
    """Stage a private Hugging Face push with an auto-generated Model Card (never pushes without confirm)."""
    from lab.surgery import prepare_hf_push

    res = prepare_hf_push(version_id=version_id, repo_id=repo_id)
    console.print(
        f"[yellow]Staged PRIVATE HF Push (not uploaded — awaits confirm):[/yellow] repo={res['repo_id']}\n"
        f"  Model Card: {res['card_path']}\n  Confirm Token: [magenta]{res['confirm_token']}[/magenta]"
    )


@export_app.command("hf-confirm")
def cmd_export_hf_confirm(
    version_id: str = typer.Argument(...),
    token: str = typer.Option(..., "--token"),
) -> None:
    """Confirm and execute a staged private Hugging Face Hub push."""
    from lab.surgery import confirm_hf_push

    res = confirm_hf_push(version_id=version_id, confirm_token=token)
    console.print(f"[bold green]Pushed private HF repo:[/bold green] {res['url']}")


@models_app.command("versions")
def cmd_models_versions() -> None:
    """List all local ModelVersions with parent lineage, stage, quant format, and Elo."""
    from sqlmodel import col, select
    from lab.db import init_db, session_scope
    from lab.models import ModelVersion

    init_db()
    with session_scope() as s:
        rows = list(s.exec(select(ModelVersion).order_by(col(ModelVersion.created_at).desc())).all())
    t = Table(title=f"Local ModelVersions ({len(rows)})")
    t.add_column("ID")
    t.add_column("Name")
    t.add_column("Stage/Fmt")
    t.add_column("Parent")
    t.add_column("Elo")
    for r in rows:
        t.add_row(r.id, r.name, f"{r.stage}/{r.quant_format}", str(r.parent_id or "-"), f"{r.elo_rating:.1f}")
    console.print(t)


@models_app.command("estimate")
def cmd_models_estimate(
    model_id: str = typer.Argument("meta-llama/Llama-3.1-8B"),
    params_b: Optional[float] = typer.Option(None, "--params-b"),
    method: str = typer.Option("qlora", "--method"),
) -> None:
    """Estimate per-method memory fit on M1 Mac and cheapest SkyPilot cloud GPU $/hr."""
    from lab.mcp_server import estimate

    console.print_json(estimate(model_id=model_id, params_b=params_b, sub_method=method))


@recipes_app.command("show")
def cmd_recipes_show(recipe_id: str = typer.Argument(...)) -> None:
    """Print the full versioned YAML of a recipe."""
    from lab.db import session_scope
    from lab.models import Recipe

    with session_scope() as s:
        r = s.get(Recipe, recipe_id)
    if not r:
        console.print(f"[red]Recipe {recipe_id} not found[/red]")
        raise typer.Exit(1)
    console.print(r.yaml_content)


@recipes_app.command("update-yaml")
def cmd_recipes_update_yaml(
    recipe_id: str = typer.Argument(...),
    yaml_file: str = typer.Argument(..., help="Path to updated YAML file"),
) -> None:
    """Update a recipe from a YAML file and increment its version."""
    from pathlib import Path
    from lab.recipes import update_recipe_yaml

    r = update_recipe_yaml(recipe_id, Path(yaml_file).read_text(encoding="utf-8"))
    console.print(f"[green]Updated {r.id} -> v{r.version}[/green]")


@jobs_app.command("status")
def cmd_jobs_status(job_id: str = typer.Argument(...)) -> None:
    """Show detailed job status, latest metrics, checkpoints, and log tail."""
    from lab.mcp_server import job_status

    console.print_json(job_status(job_id))


@cloud_app.command("ledger")
def cmd_cloud_ledger() -> None:
    """List CostLedger dry-run, reserved, and settled entries."""
    from sqlmodel import col, select
    from lab.db import session_scope
    from lab.models import CostLedger

    with session_scope() as s:
        rows = list(s.exec(select(CostLedger).order_by(col(CostLedger.created_at).desc()).limit(25)).all())
    t = Table(title="SkyPilot CostLedger")
    t.add_column("ID")
    t.add_column("Status")
    t.add_column("GPU")
    t.add_column("Est USD")
    t.add_column("Actual USD")
    t.add_column("Notes")
    for r in rows:
        t.add_row(r.id, r.status, r.gpu_type, f"${r.estimated_usd:.4f}", f"${r.actual_usd:.4f}", r.notes)
    console.print(t)


@evals_app.command("compare")
def cmd_evals_compare(
    version_a_id: str = typer.Argument(...),
    version_b_id: str = typer.Argument(...),
) -> None:
    """Compare two ModelVersions head-to-head across benchmarks, speed, size, and Elo."""
    from lab.mcp_server import compare_versions_data

    console.print_json(json.dumps(compare_versions_data(version_a_id, version_b_id)))


@arena_app.command("battle")
def cmd_arena_battle(
    prompt: str = typer.Argument(...),
    version_a: Optional[str] = typer.Option(None, "--a"),
    version_b: Optional[str] = typer.Option(None, "--b"),
) -> None:
    """Start a blind A/B chat match in the terminal."""
    from lab.arena import create_blind_battle

    b = create_blind_battle(prompt=prompt, version_a_id=version_a, version_b_id=version_b)
    console.print(f"[bold]Match ID:[/bold] [cyan]{b['match_id']}[/cyan] (identities hidden until `lab arena vote`)")
    console.print(f"\n[bold yellow]--- Assistant A ({b['latency_a_ms']} ms) ---[/bold yellow]\n{b['response_a']}")
    console.print(f"\n[bold yellow]--- Assistant B ({b['latency_b_ms']} ms) ---[/bold yellow]\n{b['response_b']}")


@arena_app.command("vote")
def cmd_arena_vote(
    match_id: str = typer.Argument(...),
    winner: str = typer.Argument(..., help="a | b | tie"),
) -> None:
    """Vote on a blind Arena match, reveal model identities, and update persistent Elo."""
    from lab.arena import record_arena_vote

    res = record_arena_vote(match_id=match_id, winner=winner)
    console.print_json(json.dumps(res))


@settings_app.command("show")
def cmd_settings_show() -> None:
    """Display all LAB guardrails and settings."""
    from sqlmodel import select
    from lab.db import init_db, session_scope
    from lab.models import AppSetting

    init_db()
    with session_scope() as s:
        cfg = {r.key: json.loads(r.value_json) for r in s.exec(select(AppSetting)).all()}
    console.print_json(json.dumps(cfg))


@settings_app.command("set")
def cmd_settings_set(
    monthly_budget_usd: Optional[float] = typer.Option(None, "--monthly-budget-usd"),
    autostop_minutes: Optional[int] = typer.Option(None, "--autostop-minutes"),
    min_free_disk_gb: Optional[float] = typer.Option(None, "--min-free-disk-gb"),
    contamination_threshold: Optional[float] = typer.Option(None, "--contamination-threshold"),
) -> None:
    """Update monthly budget cap, SkyPilot autostop minutes, disk floor, or contamination threshold."""
    from lab.db import set_app_setting

    if monthly_budget_usd is not None:
        set_app_setting("monthly_budget_usd", monthly_budget_usd)
    if autostop_minutes is not None:
        set_app_setting("skypilot_autostop_minutes", autostop_minutes)
    if min_free_disk_gb is not None:
        set_app_setting("min_free_disk_gb", min_free_disk_gb)
    if contamination_threshold is not None:
        set_app_setting("contamination_threshold", contamination_threshold)
    console.print("[green]Updated LAB settings.[/green]")


@app.command("mcp")
def cmd_mcp() -> None:
    """Run the LAB Model Context Protocol (MCP) stdio server for Claude Code / AI agents."""
    from lab.mcp_server import main as run_mcp

    run_mcp()


if __name__ == "__main__":
    app()
