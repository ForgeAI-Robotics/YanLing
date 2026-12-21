"""Provider-specific asynchronous video APIs behind one media contract."""
import os
import time
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen

from ..artifacts import write_json
from .search import request_json


class MissingCredential(RuntimeError):
    pass


def download(url, target, headers=None, max_bytes=512*1024*1024):
    if urlsplit(url).scheme != 'https':
        raise ValueError('Video downloads require HTTPS')
    temporary = target.with_suffix('.partial')
    try:
        with urlopen(Request(url, headers=headers or {}), timeout=120) as response, temporary.open('wb') as stream:
            total = 0
            while block := response.read(1024*1024):
                total += len(block)
                if total > max_bytes:
                    raise ValueError('Video exceeds configured download limit')
                stream.write(block)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _wan(prompt, model, base, headers, parameters, output, config, request, fetch, wait):
    if base != "https://dashscope.aliyuncs.com/api/v1":
        raise ValueError("Expected the Beijing DashScope endpoint")
    if len(prompt) > 1500:
        raise ValueError("Shorten the task to fit the Wan prompt limit")
    payload = {"model": model, "input": {"prompt": prompt}, "parameters": parameters}
    result = request(
        base + "/services/aigc/video-generation/video-synthesis",
        {**headers, "X-DashScope-Async": "enable"}, payload,
    )
    job = result.get("output", {})
    job_id = job.get("task_id")
    if not job_id:
        raise RuntimeError(f"Wan submission failed: {result.get('code', 'no task ID')}")
    poll = base + "/tasks/" + quote(job_id, safe="")
    deadline = time.monotonic() + config.get("timeout_seconds", 1800)
    for attempt in range(config.get("max_polls", 180) + 1):
        status = job.get("task_status")
        # Signed media URLs are temporary credentials. Keep only job metadata.
        write_json(output / "operation.json", {
            "id": job_id, "status": status, "code": job.get("code") or result.get("code"),
        })
        if status == "SUCCEEDED":
            target = output / "provider_original.mp4"
            fetch(job["video_url"], target)
            return target, {"provider": "dashscope-wan", "model": model, "operation": job_id}
        if status not in {"PENDING", "RUNNING"}:
            raise RuntimeError(f"Wan job {job_id} ended: {status}; see operation.json")
        if time.monotonic() >= deadline or attempt == config.get("max_polls", 180):
            raise TimeoutError(f"Wan job {job_id} pending; check before resubmitting")
        wait(config.get("poll_seconds", 10))
        result = request(poll, headers)
        job = result.get("output", {})


def generate(prompt, config, output, *, request=request_json, fetch=download, wait=time.sleep):
    provider = config['provider']
    if provider == 'gemini-veo':
        from .veo import generate as veo
        if not os.getenv(config['credential_env']):
            raise MissingCredential(f"Configure {config['credential_env']} to enable {provider}")
        return veo(prompt, config, output)
    key = os.getenv(config['credential_env'])
    private = config.get("_wan_settings", {}) if provider == "dashscope-wan" else {}
    key = key or private.get("DASHSCOPE_API_KEY")
    if not key:
        raise MissingCredential(f"Configure {config['credential_env']} to enable {provider}")
    model = os.getenv(config.get('override_env','')) or private.get('YANLING_WAN_MODEL') or config['model']
    conditioned = (Path(__file__).parents[1]/'prompts/video.txt').read_text()+'\n\nUSER TASK:\n'+prompt
    (output/'conditioned_prompt.txt').write_text(conditioned)
    base = config['base_url'].rstrip('/')
    headers = {'Authorization':f'Bearer {key}', 'Content-Type':'application/json'}
    parameters = dict(config.get('parameters', {}))
    if provider == "dashscope-wan":
        return _wan(conditioned, model, base, headers, parameters, output, config, request, fetch, wait)
    if provider == 'openrouter-video':
        submit = base+'/videos'
        payload = {'model':model, 'prompt':conditioned, **parameters}
    elif provider == 'runway':
        submit = base+'/text_to_video'
        headers['X-Runway-Version'] = '2024-11-06'
        payload = {'model':model, 'promptText':conditioned, **parameters}
    elif provider == 'luma':
        submit = base+'/generations/video'
        payload = {'model':model, 'prompt':conditioned, **parameters}
    else:
        raise ValueError(f'Unsupported video protocol {provider}')
    # Never automatically re-submit a paid job after a timeout.
    operation = request(submit, headers, payload)
    job_id = str(operation['id'])
    write_json(output/'operation.json', operation)
    if provider == 'openrouter-video':
        poll = urljoin(base+'/', operation.get('polling_url') or f'videos/{quote(job_id,safe="")}')
        if urlsplit(poll).netloc != urlsplit(base).netloc:
            raise ValueError('Refusing to forward API credentials to a foreign polling host')
    else:
        poll = base+('/tasks/' if provider == 'runway' else '/generations/')+quote(job_id,safe='')
    deadline = time.monotonic()+config.get('timeout_seconds',1800)
    for _ in range(config.get('max_polls',180)):
        state = str(operation.get('status',operation.get('state','pending'))).lower()
        if state in {'failed','cancelled','canceled','expired'}:
            raise RuntimeError(f'{provider} job {job_id} ended: {state}; see operation.json')
        if state in {'completed','succeeded'}:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Job {job_id} remains pending; retained operation.json; do not resubmit blindly')
        wait(config.get('poll_seconds',10))
        operation = request(poll, headers)
        write_json(output/'operation.json', operation)
    else:
        raise TimeoutError(f'Polling budget exceeded for {job_id}')
    target = output/'provider_original.mp4'
    if provider == 'openrouter-video':
        fetch(base+'/videos/'+quote(job_id,safe='')+'/content?index=0', target, headers)
    elif provider == 'runway':
        fetch(operation['output'][0], target)
    else:
        fetch(operation['assets']['video'], target)
    return target, {'provider':provider,'model':model,'operation':job_id}
