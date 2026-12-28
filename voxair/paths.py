"""Where everything lives, and the model files that are downloaded on first use."""
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VOXAIR_DATA", ROOT / "data")).resolve()
MODELS, VOICES, WORK = DATA / "models", DATA / "voices", DATA / "work"
LINES = Path(__file__).resolve().parent / "make" / "lines_ja.txt"

RVC = ("lj1995/VoiceConversionWebUI", "e6d0c1a17da07c33557852f9dfa2bd44cc75737d")
CAMP = ("funasr/campplus", "4fabf087b172c8d3c2e461a824025321bfab0240")
WHISPER = ("openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9")
VOXCPM = ("openbmb/VoxCPM2", "7936080b41163874f38610f46f438e2c0757f9fd")

# (repository, file, size in bytes). Revisions are pinned, so an update upstream cannot change VOX Air.
LIVE = [
    (RVC, "hubert_base/config.json", 1492),
    (RVC, "hubert_base/pytorch_model.bin", 189206711),
    (RVC, "rmvpe.pt", 181184272),
]
CHECK = [(CAMP, "campplus_cn_common.bin", 28036335)]
MAKE = [
    (RVC, "pretrained_v2/f0G48k.pth", 75465569),
    (RVC, "pretrained_v2/f0D48k.pth", 142875703),
]
WHOLE = [(WHISPER, 1624000000), (VOXCPM, 4965000000)]  # complete repositories


def file(entry):
    """Path of one pinned model file; downloads it if it is missing."""
    from huggingface_hub import hf_hub_download
    (repo, rev), name, _ = entry
    return hf_hub_download(repo, name, revision=rev, cache_dir=MODELS)


def _done(repo_rev):
    return MODELS / f"{repo_rev[0].replace('/', '--')}.{repo_rev[1][:8]}.complete"


def folder(repo_rev):
    """Folder of one pinned repository; downloads it the first time and stays offline afterwards."""
    from huggingface_hub import snapshot_download
    done = _done(repo_rev)
    p = snapshot_download(repo_rev[0], revision=repo_rev[1], cache_dir=MODELS, local_files_only=done.exists(),
                          allow_patterns=["*.json", "*.safetensors", "*.pth", "*.txt", "*.model", "*.py"])
    done.touch()
    return p


def missing(entries):
    """Entries that are not on this PC yet."""
    from huggingface_hub import try_to_load_from_cache
    return [e for e in entries if not isinstance(try_to_load_from_cache(e[0][0], e[1], cache_dir=MODELS, revision=e[0][1]), str)]


def folder_missing(repo_rev):
    return not _done(repo_rev).exists()
