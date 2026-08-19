#!/usr/bin/env python
"""Video Stabilizer CLI entry point"""

import asyncio
import sys
from pathlib import Path
import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from videostabilizer.config.settings import settings
from videostabilizer.core.pipeline import VideoStabilizationPipeline, ProcessingContext
from videostabilizer.core.types import StabilizationRequest, AlgorithmType, VideoFormat, VideoCodec
from videostabilizer.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)
console = Console()


@click.group()
@click.option("--debug", is_flag=True, help="Enable debug mode")
@click.option("--gpu/--no-gpu", default=True, help="Enable GPU acceleration")
def cli(debug: bool, gpu: bool):
    """Video Stabilizer - Transform shaky videos into smooth footage"""
    settings.debug = debug
    settings.gpu_enabled = gpu
    configure_logging()


@cli.command()
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_path", type=click.Path(path_type=Path))
@click.option(
    "--algorithm",
    type=click.Choice([a.value for a in AlgorithmType]),
    default="hybrid",
    help="Stabilization algorithm",
)
@click.option(
    "--strength",
    type=float,
    default=0.8,
    help="Stabilization strength (0-1)",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice([f.value for f in VideoFormat]),
    default="mp4",
    help="Output format",
)
@click.option(
    "--codec",
    type=click.Choice([c.value for c in VideoCodec]),
    default="h264",
    help="Output codec",
)
@click.option(
    "--crop-factor",
    type=float,
    default=0.1,
    help="Border crop factor (0-0.5)",
)
@click.option(
    "--rolling-shutter/--no-rolling-shutter",
    default=True,
    help="Enable rolling shutter correction",
)
def stabilize(
    input_path: Path,
    output_path: Path,
    algorithm: str,
    strength: float,
    output_format: str,
    codec: str,
    crop_factor: float,
    rolling_shutter: bool,
):
    """Stabilize a video file"""
    
    async def run():
        request = StabilizationRequest(
            input_url=str(input_path),
            algorithm=AlgorithmType(algorithm),
            strength=strength,
            output_format=VideoFormat(output_format),
            output_codec=VideoCodec(codec),
            crop_factor=crop_factor,
            rolling_shutter_correction=rolling_shutter,
        )
        
        pipeline = VideoStabilizationPipeline(
            max_concurrent_jobs=1,
            gpu_enabled=settings.gpu_enabled,
            gpu_device_ids=settings.gpu_device_ids,
        )
        await pipeline.start()
        
        job_id = __import__("uuid").uuid4()
        context = ProcessingContext(
            job_id=job_id,
            request=request,
            input_path=input_path,
            output_path=output_path,
        )
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing...", total=100)
            
            async def update(p):
                progress.update(task, completed=p.progress_percent, description=p.current_stage)
            
            context.progress_callback = update
            
            result = await pipeline.process_video(context)
        
        await pipeline.stop()
        
        if result.status.name == "COMPLETED":
            console.print(f"[green]✓[/green] Stabilization complete: {output_path}")
            console.print(f"  Processing time: {result.processing_time_seconds:.1f}s")
            console.print(f"  Algorithm: {result.algorithm_used.value}")
            console.print(f"  Smoothness: {result.metrics.motion_smoothness:.3f}")
            console.print(f"  Crop ratio: {result.metrics.crop_ratio:.2f}")
        else:
            console.print(f"[red]✗[/red] Failed: {result.error_message}")
            sys.exit(1)
    
    asyncio.run(run())


@cli.command()
@click.option("--host", default="0.0.0.0", help="Host to bind")
@click.option("--port", default=8000, help="Port to bind")
@click.option("--workers", default=4, help="Number of workers")
def serve(host: str, port: int, workers: int):
    """Start the API server"""
    import uvicorn
    uvicorn.run(
        "videostabilizer.api.main:app",
        host=host,
        port=port,
        workers=workers if not settings.debug else 1,
        reload=settings.debug,
    )


@cli.command()
def list_algorithms():
    """List available stabilization algorithms"""
    from videostabilizer.algorithms import list_algorithms
    console.print("Available algorithms:")
    for algo in list_algorithms():
        console.print(f"  • {algo.value}")


@cli.command()
@click.argument("model_path", type=click.Path(exists=True, path_type=Path))
@click.option("--algorithm", type=click.Choice(["raft", "stable_net"]), default="raft")
def benchmark(model_path: Path, algorithm: str):
    """Benchmark a model"""
    console.print(f"Benchmarking {algorithm} model from {model_path}")
    # TODO: Implement benchmarking
    console.print("[yellow]Not implemented yet[/yellow]")


if __name__ == "__main__":
    cli()