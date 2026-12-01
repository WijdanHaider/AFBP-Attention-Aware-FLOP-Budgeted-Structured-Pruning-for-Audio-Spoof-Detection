"""Original-waveform codec preparation; shared artifacts are model-independent."""
import json
import re
from pathlib import Path
import subprocess
import time
import urllib.request
import importlib.util
from finish_core import sha, digest, read_json, write_json, BudgetStop


def command(args, budget=None):
    if budget:
        budget.check(reserve=False)
    result = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                            timeout=min(300, max(1, budget.remaining()-1)) if budget else 300,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed: {result.stderr[-4000:]}')
    return result.stdout


def ffmpeg_info(cfg):
    exe = cfg['ffmpeg']
    version = command([exe, '-version'])
    encoders = command([exe, '-hide_banner', '-encoders'])
    for required in ('libmp3lame', 'libopus'):
        if required not in encoders:
            raise RuntimeError(f'FFmpeg encoder missing: {required}')
    return dict(executable=exe, version=version, encoders=encoders,
                ffprobe_version=command([cfg['ffprobe'],'-version']),
                policy='Independent original FLAC -> codec -> float PCM mono16k; no chained encoding',
                mp3='libmp3lame CBR, 16kHz, Xing gapless metadata',
                opus='libopus CBR vbr=off, 48kHz, 20ms, application=audio',
                decoder='FFmpeg native mp3float/opus; honours Xing/LAME delay and Opus pre-skip',
                resampler='FFmpeg swresample, output mono 16000 Hz; opus 16k->48k->16k',
                alignment='Gapless metadata, residual lag check; <=10ms tail trim/pad only; no signal shifting')


def audio_path(cfg, row, split='eval'):
    return Path(cfg['audio_roots'][split]) / f'{row["id"]}.flac'


def read_wave(path):
    import soundfile as sf
    import numpy as np
    y, sr = sf.read(path, dtype='float64')
    if sr != 16000 or y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all():
        raise ValueError(f'Expected finite nonempty original mono16k waveform: {path}')
    return y


def alignment(original, decoded):
    import numpy as np
    from scipy.signal import correlate, correlation_lags
    difference = len(decoded)-len(original)
    if abs(difference) > 160:
        raise ValueError(f'Decoder duration difference exceeds 10 ms: {difference} samples')
    length = min(len(original), len(decoded), 32000)
    x, y = original[:length], decoded[:length]
    if np.linalg.norm(x)*np.linalg.norm(y) < 1e-10:
        return dict(sample_difference=difference, residual_lag_samples=None,
                    alignment_status='low_energy_not_measurable')
    corr = correlate(y, x, mode='full', method='fft')
    lags = correlation_lags(len(y), len(x))
    keep = abs(lags) <= 128
    index = int(np.argmax(corr[keep]))
    lag = int(lags[keep][index])
    similarity = float(corr[keep][index]/(np.linalg.norm(x)*np.linalg.norm(y)))
    if abs(lag) > 16 or similarity < .25:
        raise ValueError(f'Codec alignment failed: lag={lag} correlation={similarity:.3f}')
    return dict(sample_difference=difference, residual_lag_samples=lag,
                normalized_correlation=similarity, alignment_status='verified_within_1ms')


def transform(cfg, row, condition, budget=None):
    import numpy as np
    import soundfile as sf
    original_path = audio_path(cfg, row)
    if condition == 'clean':
        return original_path
    root = Path(cfg['work_root'])/'audio'/condition
    root.mkdir(parents=True, exist_ok=True)
    output = root/f'{row["id"]}.wav'
    meta_path = root/f'{row["id"]}.json'
    source_hash = sha(original_path)
    identity = dict(source_sha256=source_hash, condition=condition,
                    ffmpeg_sha256=digest(cfg['ffmpeg_provenance']))
    if output.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if meta['identity'] != identity or meta['waveform_sha256'] != sha(output):
            raise ValueError(f'Codec artifact identity/hash changed: {output}')
        return output
    codec, bitrate = condition.split('_')
    if condition not in ('mp3_32', 'mp3_64', 'opus_16', 'opus_32'):
        raise ValueError('Condition outside fixed codec grid')
    encoded = root/f'{row["id"]}.partial.{"mp3" if codec == "mp3" else "ogg"}'
    decoded_path = root/f'{row["id"]}.partial.wav'
    # Only our exact incomplete files can be replaced, never source audio.
    for path in (encoded, decoded_path):
        if path.exists(): path.unlink()
    encoder = ['-c:a', 'libmp3lame', '-b:a', bitrate+'k', '-abr', '0', '-ar', '16000', '-write_xing', '1'] if codec == 'mp3' else [
        '-c:a', 'libopus', '-b:a', bitrate+'k', '-vbr', 'off', '-application', 'audio', '-frame_duration', '20', '-ar', '48000']
    tick = time.perf_counter()
    command([cfg['ffmpeg'], '-nostdin', '-hide_banner', '-loglevel', 'error', '-n', '-i', original_path,
             '-ac', '1', *encoder, encoded], budget)
    encoded_info=json.loads(command([cfg['ffprobe'],'-v','error','-show_streams','-show_format','-of','json',encoded],budget))
    if int(encoded_info['streams'][0]['sample_rate']) != (16000 if codec=='mp3' else 48000):
        raise ValueError('Encoded intermediate sample rate does not match declared protocol')
    decoder = 'mp3float' if codec == 'mp3' else 'opus'
    command([cfg['ffmpeg'], '-nostdin', '-hide_banner', '-loglevel', 'error', '-n', '-c:a', decoder,
             '-i', encoded, '-ac', '1', '-ar', '16000', '-c:a', 'pcm_f32le', decoded_path], budget)
    original, decoded = read_wave(original_path), read_wave(decoded_path)
    info = alignment(original, decoded)
    fixed = np.pad(decoded[:len(original)], (0, max(0, len(original)-len(decoded))))
    final_tmp = root/f'{row["id"]}.aligned.wav'
    sf.write(final_tmp, fixed, 16000, subtype='FLOAT')
    final_tmp.replace(output)
    write_json(meta_path, dict(identity=identity, waveform_sha256=sha(output), alignment=info,
        original_samples=len(original), decoded_samples=len(decoded), final_samples=len(fixed),
        codec_roundtrip_seconds=time.perf_counter()-tick, encoder=encoder, decoder=decoder,
        tail_adjustment_samples=len(original)-len(decoded), encoded_stream_metadata=encoded_info,
        encoded_bitstream_sha256=sha(encoded)))
    encoded.unlink()
    decoded_path.unlink()
    return output


def mel(waveform, preprocessing):
    import numpy as np
    import librosa
    p = preprocessing
    if p['profile'] == 'first':
        waveform = np.pad(waveform[:p['MAX_AUDIO_LEN']], (0, max(0, p['MAX_AUDIO_LEN']-len(waveform))))
    spec = librosa.feature.melspectrogram(y=waveform, sr=p['SAMPLING_RATE'], n_mels=p['N_MELS'],
        n_fft=p['N_FFT'], hop_length=p['HOP_LENGTH'])
    feature = np.asarray(librosa.power_to_db(spec, ref=np.max), dtype=np.float32)
    if p['profile'] == 'first':
        feature = np.pad(feature[:, :p['SEGMENT_FRAMES']], ((0, 0), (0, max(0, p['SEGMENT_FRAMES']-feature.shape[1]))))
    if not np.isfinite(feature).all():
        raise ValueError('Nonfinite recomputed mel')
    return feature


def features(cfg, row, condition, preprocessing, budget=None):
    import numpy as np
    wave = transform(cfg, row, condition, budget)
    root = Path(cfg['work_root'])/'features'/digest(preprocessing)[:16]/condition
    root.mkdir(parents=True, exist_ok=True)
    path = root/f'{row["id"]}.npy'
    meta_path = path.with_suffix('.json')
    identity = dict(waveform_sha256=sha(wave), preprocessing=preprocessing)
    if path.exists() and meta_path.exists():
        old = read_json(meta_path)
        if old['identity'] != identity or old['feature_sha256'] != sha(path):
            raise ValueError('Feature identity/hash mismatch')
        return np.load(path, allow_pickle=False)
    value = mel(read_wave(wave), preprocessing)
    tmp = path.with_suffix('.writing')
    with tmp.open('wb') as f: np.save(f, value, allow_pickle=False)
    tmp.replace(path)
    write_json(meta_path, dict(identity=identity, feature_sha256=sha(path)))
    return value


def resolve_aasist_commit(cfg):
    """Resolve the public author repository without the rate-limited REST API."""
    explicit=cfg.get('aasist_commit')
    if explicit:
        if not re.fullmatch(r'[0-9a-fA-F]{40}',str(explicit)):
            raise ValueError('aasist_commit must be a full 40-character Git commit SHA')
        return explicit.lower(),'explicit_config_pin'
    errors=[]
    try:
        output=command(['git','ls-remote','https://github.com/clovaai/aasist.git','refs/heads/main'])
        commit=output.split()[0]
        if re.fullmatch(r'[0-9a-f]{40}',commit): return commit,'git_ls_remote'
        errors.append('git returned no full commit SHA')
    except Exception as exc: errors.append('git: '+str(exc))
    for url,patterns in [
        ('https://github.com/clovaai/aasist',
         [r'"currentOid"\s*:\s*"([0-9a-f]{40})"',r'/clovaai/aasist/commit/([0-9a-f]{40})']),
        ('https://github.com/clovaai/aasist/commits/main.atom',
         [r'<id>tag:github.com,2008:Grit::Commit/([0-9a-f]{40})</id>'])]:
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (AFBP evaluation)'})
            with urllib.request.urlopen(request,timeout=30) as response:
                value=response.read().decode('utf-8')
            for pattern in patterns:
                match=re.search(pattern,value)
                if match: return match.group(1),'public_web_metadata'
            errors.append(url+': commit SHA not present')
        except Exception as exc: errors.append(url+': '+str(exc))
    raise RuntimeError('Cannot resolve official AASIST commit without API. Set aasist_commit to an author-repository full SHA. Details: '+str(errors))


def prepare_aasist(cfg):
    """Fetch versioned files from the authors' repo; never invoke their trainer."""
    root = Path(cfg['aasist_root'])
    root.mkdir(parents=True, exist_ok=True)
    lock = root/'provenance.json'
    if lock.exists():
        meta = read_json(lock)
        if any(sha(root/name) != item['sha256'] for name, item in meta['files'].items()):
            raise ValueError('Official AASIST files changed after download')
        return meta
    pending = root/'download_progress.json'
    if pending.exists():
        saved = read_json(pending)
        commit, files = saved['commit'], saved['files']
        resolution=saved.get('resolution_method','previously_pinned_download')
    else:
        commit,resolution=resolve_aasist_commit(cfg)
        files = {}
        write_json(pending,dict(commit=commit,files=files,resolution_method=resolution))
    for name in ('models/AASIST.py', 'models/weights/AASIST-L.pth', 'config/AASIST-L.conf',
                 'data_utils.py', 'main.py', 'README.md', 'LICENSE'):
        url = f'https://raw.githubusercontent.com/clovaai/aasist/{commit}/{name}'
        path = root/name
        if name in files:
            if not path.is_file() or sha(path)!=files[name]['sha256']:
                raise ValueError(f'Partially downloaded asset changed: {path}')
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            value = response.read()
        if value.startswith(b'version https://git-lfs.github.com'):
            raise ValueError('Checkpoint is an LFS pointer, not model bytes')
        if path.exists():
            if path.read_bytes()!=value:
                raise ValueError(f'Untracked asset differs from pinned author bytes: {path}')
        else:
            tmp = path.with_suffix(path.suffix+'.download')
            tmp.write_bytes(value)
            tmp.replace(path)
        files[name] = dict(url=url, sha256=sha(path), bytes=len(value))
        write_json(pending,dict(commit=commit,files=files,resolution_method=resolution))
    meta = dict(repository='https://github.com/clovaai/aasist', commit=commit, files=files,
                resolution_method=resolution,
                provenance='Author repository pinned commit over HTTPS; locally recorded SHA256, not an author-signed checksum',
                replication='one released checkpoint; never count timing repetitions as seeds')
    write_json(lock, meta)
    return meta


def native_aasist_pad(wave, length=64600):
    import numpy as np
    if len(wave) >= length: return wave[:length]
    return np.tile(wave, int(length/len(wave))+1)[:length]


def load_aasist(cfg, device):
    import torch
    root = Path(cfg['aasist_root'])
    provenance = read_json(root/'provenance.json')
    for name, item in provenance['files'].items():
        if sha(root/name) != item['sha256']:
            raise ValueError(f'AASIST provenance mismatch: {name}')
    config = read_json(root/'config/AASIST-L.conf')
    if config['model_config']['nb_samp'] != 64600:
        raise ValueError('Native AASIST-L input length changed')
    spec = importlib.util.spec_from_file_location('icci_official_aasist', root/'models/AASIST.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(config['model_config']).to(device)
    state = torch.load(root/'models/weights/AASIST-L.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, provenance
