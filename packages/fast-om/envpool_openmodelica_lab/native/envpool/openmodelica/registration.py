"""各后端分别注册；模型文件为离线导出产物。"""

from pathlib import Path

from envpool.registration import register

ROOT = Path(__file__).resolve().parents[4]
ASSETS = (
    ROOT / "artifacts"
    if (ROOT / "artifacts").is_dir()
    else Path(__file__).resolve().parent / "assets"
)
for task, file, h, gamma in [
    ("VSG39Load-v0", "load39_harmonic_foh_h0.0001_warmup20.bin", 0.0001, 0.995),
    ("VSG39Fault-v0", "fault39_h0.001.bin", 0.001, 0.9995),
    ("VSG118Fault-v0", "fault118_69.bin", 0.001, 0.9995),
    ("VSG118TwoFault-v0", "fault118_69_89.bin", 0.001, 0.9995),
    ("VSG39FMU-v0", "fmu39.bin", 0.0001, 0.995),
]:
    register(
        task_id=task,
        import_path="envpool.openmodelica",
        spec_cls="VSGEnvSpec",
        dm_cls="VSGDMEnvPool",
        gymnasium_cls="VSGGymnasiumEnvPool",
        model_file=str(ASSETS / file),
        fmu_dir=str(ASSETS / "fmu39"),
        h=h,
        gamma=gamma,
        fractions=[0.2] if "FMU" in task else [3.0],
    )
