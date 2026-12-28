# 使っているもの

VOX Air本体は [MITライセンス](LICENSE) です。次のソフトウェアとAIモデルを使っています。

## このリポジトリに入っているコード

| 場所 | もと | ライセンス |
| --- | --- | --- |
| `voxair/nets/*.py` | [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)（必要な部分だけに整理） | MIT（[`LICENSE.RVC`](voxair/nets/LICENSE.RVC)） |
| `voxair/nets/campplus/` | [3D-Speaker](https://github.com/modelscope/3D-Speaker) | Apache-2.0（[`LICENSE`](voxair/nets/campplus/LICENSE)） |

## はじめて使うときにダウンロードするAIモデル

リポジトリには入っていません。それぞれの配布元から、決まった版をダウンロードします。

| モデル | 使いみち | ライセンス（配布元の表記） |
| --- | --- | --- |
| [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI)（HuBERT、RMVPE、RVC v2の学習前モデル） | 変換、学習 | MIT |
| [funasr/campplus](https://huggingface.co/funasr/campplus) | 声の似具合の確認 | Apache-2.0 |
| [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 素材の読み上げ | Apache-2.0 |
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 読み間違いの確認 | MIT |

## インストーラーが入れるライブラリ

PyTorch、torchaudio、NumPy、SciPy、soundfile、uvicorn、websockets、psutil（BSD）、Transformers、huggingface_hub、hf-xet、safetensors、SentencePiece、VoxCPM（Apache-2.0）、FastAPI、Pydantic、einops（MIT）、librosa（ISC）、[uv](https://github.com/astral-sh/uv)（MITまたはApache-2.0）。NVIDIAのCUDAライブラリはPyTorchに含まれていて、NVIDIAの利用条件に従います。
