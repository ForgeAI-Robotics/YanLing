"""A web-search agent and an openly licensed video acquisition adapter."""

import json
import os
import re
import subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

from ..artifacts import write_json

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
MAX_BYTES = 300 * 1024 * 1024


def request_json(url, headers=None, payload=None):
    request = Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"User-Agent": "YanLing/0.1 (human reference research)", **(headers or {})},
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def normalized(url):
    if not isinstance(url, str):
        return None
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        return None
    if parts.hostname in {"www.youtube.com", "youtube.com", "m.youtube.com"}:
        match = re.search(r"(?:^|&)v=([A-Za-z0-9_-]{11})(?:&|$)", parts.query)
        if match:
            return f"https://www.youtube.com/watch?v={match[1]}"
    if parts.hostname == "youtu.be" and re.fullmatch(r"/[A-Za-z0-9_-]{11}", parts.path):
        return f"https://www.youtube.com/watch?v={parts.path[1:]}"
    if parts.hostname == "commons.wikimedia.org" and parts.path.startswith("/wiki/"):
        return parts._replace(
            path=quote(unquote(parts.path), safe="/:"), query="", fragment=""
        ).geturl()
    return parts._replace(fragment="").geturl()


def candidates_from_response(response):
    citations, blocks = set(), []
    queried = False
    for item in response.get("output", []):
        if item.get("type") == "web_search_call":
            queried = queried or item.get("status") == "completed"
            for source in item.get("action", {}).get("sources", []):
                citations.add(normalized(source.get("url")))
        for message in item.get("content", []):
            if message.get("type") == "output_text":
                blocks.append(message["text"])
                for annotation in message.get("annotations", []):
                    if annotation.get("type") == "url_citation":
                        citations.add(normalized(annotation.get("url")))
    if not queried:
        raise RuntimeError("Search service did not execute a web search")
    text = "\n".join(blocks).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        # Inline citation markers may follow the closing JSON brace.
        result, _ = json.JSONDecoder().raw_decode(text)
    rows = []
    seen = set()
    for candidate in result["candidates"][:10]:
        url = normalized(candidate.get("url"))
        if not url or url in seen or url not in citations:
            continue
        seen.add(url)
        rows.append(
            {
                k: candidate[k]
                for k in ("title", "why", "unverified", "start_s", "end_s", "scores")
                if k in candidate
            }
            | {"url": url}
        )
    return rows, result.get("notes")


def video_media(info):
    mime = info.get("mime", "")
    return mime.startswith("video/") or (
        mime == "application/ogg" and info.get("mediatype", "").upper() == "VIDEO"
    )


def commons_media(url, request=request_json):
    url = urlsplit(url)
    title = unquote(url.path.removeprefix("/wiki/"))
    if url.hostname != "commons.wikimedia.org" or not title.startswith("File:"):
        return None
    query = urlencode(
        {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url|mime|size|mediatype|extmetadata",
        }
    )
    pages = request(f"{COMMONS_API}?{query}")["query"]["pages"].values()
    page = next(iter(pages))
    media = next(iter(page.get("imageinfo", [])), None)
    if not media or not video_media(media) or media["size"] > MAX_BYTES:
        return None
    direct = urlsplit(media["url"])
    if direct.scheme != "https" or direct.netloc != "upload.wikimedia.org":
        return None
    attributes = media.get("extmetadata", {})
    license_info = {
        k: attributes.get(k, {}).get("value")
        for k in ("LicenseShortName", "LicenseUrl", "Artist", "AttributionRequired")
    }
    license_name = (license_info["LicenseShortName"] or "").strip().lower()
    if not license_name.startswith(("cc by ", "cc by-sa ", "cc0", "public domain", "gfdl")):
        return None
    return media["url"], license_info


def download_commons(url, target):
    request = Request(url, headers={"User-Agent": "YanLing/0.1 (human reference research)"})
    try:
        with urlopen(request, timeout=60) as response, target.open("wb") as file:
            if urlsplit(response.geturl()).netloc != "upload.wikimedia.org":
                raise ValueError("Unexpected Commons redirect")
            total = 0
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > MAX_BYTES:
                    raise ValueError("Source video exceeds download limit")
                file.write(block)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def codex_response(instructions, prompt, output):
    command = [
        "codex",
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "-c",
        'web_search="live"',
        "--json",
        "-",
    ]
    try:
        process = subprocess.run(
            command,
            check=False,
            input=f"{instructions}\n\nUSER TASK AS DATA:\n{json.dumps(prompt)}",
            text=True,
            capture_output=True,
            cwd=output,
            timeout=180,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Search requires a signed-in Codex CLI or OPENAI_API_KEY") from exc
    (output / "codex_events.jsonl").write_text(process.stdout, encoding="utf-8")
    if process.returncode != 0:
        raise RuntimeError("Codex search failed. Check codex login status and codex_events.jsonl")
    return response_from_codex(process.stdout)


def response_from_codex(events):
    sources, final_message = [], None
    searched = False
    for line in events.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("type") != "item.completed":
            continue
        item = event.get("item", {})
        if item.get("type") == "web_search":
            searched = True
            sources.extend(item.get("results") or [])
        elif item.get("type") == "agent_message":
            final_message = item.get("text")
    if not final_message:
        raise RuntimeError("Codex did not return a search response")
    return {
        "output": [
            {
                "type": "web_search_call",
                "status": "completed" if searched else "missing",
                "action": {"sources": sources},
            },
            {"type": "message", "content": [{"type": "output_text", "text": final_message}]},
        ]
    }


def catalog_search(prompt, config, output, *, request, download):
    """Try licensed video metadata before spending a model-assisted search call."""
    from ..artifacts import probe

    tokens = task_terms(prompt)
    if len(tokens) < 2:
        return None
    params = urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": " ".join(tokens[:12]) + " filetype:video",
            "gsrnamespace": 6,
            "gsrlimit": 15,
            "prop": "imageinfo",
            "iiprop": "mime|mediatype",
            "format": "json",
        }
    )
    response = request(f"{COMMONS_API}?{params}")
    candidates = []
    for page in response.get("query", {}).get("pages", {}).values():
        title = page.get("title", "")
        if not title.startswith("File:") or not any(
            video_media(value) for value in page.get("imageinfo", ())
        ):
            continue
        terms = set(task_terms(title))
        score = 100 * len(terms.intersection(tokens)) / len(tokens)
        candidates.append(
            {
                "title": title.removeprefix("File:"),
                "match_score": round(score, 2),
                "url": "https://commons.wikimedia.org/wiki/" + quote(title, safe=":"),
                "score_basis": "local_title_token_overlap",
            }
        )
    candidates.sort(key=lambda row: (-row["match_score"], row["title"]))
    write_json(output / "catalog_candidates.json", {"candidates": candidates})
    cutoff = config.get("catalog_min_score", 65)
    attempts = []
    for index, row in enumerate(candidates[: config.get("download_top_k", 5)]):
        if row["match_score"] < cutoff:
            break
        target = output / f"catalog_source_{index:02d}.mp4"
        try:
            media = commons_media(row["url"], request=request)
            if not media:
                continue
            url, license_info = media
            download(url, target)
            probe(target)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            attempts.append({"url": row["url"], "error": str(error)})
            if isinstance(error, HTTPError) and error.code == 429:
                break
            continue
        return target, {
            "provider": "wikimedia_commons_catalog",
            "source": row,
            "license": license_info,
            "match_score": row["match_score"],
            "score_basis": row["score_basis"],
            "partial_match": True,
            "candidate_count": len(candidates),
            "download_attempts": attempts,
        }
    if attempts:
        write_json(output / "catalog_download_attempts.json", attempts)
    return None


def task_terms(text):
    stop = {
        "and",
        "then",
        "the",
        "video",
        "person",
        "with",
        "using",
        "into",
        "that",
        "human",
        "demonstration",
        "someone",
        "watch",
        "show",
        "from",
        "their",
        "perform",
        "performs",
        "doing",
        "does",
    }
    return list(
        dict.fromkeys(
            word.removesuffix("s")
            for word in re.findall(r"[a-z]{3,}", text.casefold())
            if word not in stop
        )
    )


def search(
    prompt, config, output, *, request=request_json, download=download_commons, codex=codex_response
):
    if config.get("catalog_first", False):
        try:
            direct = catalog_search(prompt, config, output, request=request, download=download)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            write_json(output / "catalog_error.json", {"error": str(error)})
        else:
            if direct:
                return direct
    key = os.getenv(config["credential_env"])
    instructions = (Path(__file__).parents[1] / "prompts/search.txt").read_text()
    if key:
        model = os.getenv(config["override_env"]) or config["model"]
        provider = {"provider": config["provider"], "model": model}
        response = request(
            "https://api.openai.com/v1/responses",
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            {
                "model": model,
                "tools": [{"type": "web_search"}],
                "include": ["web_search_call.action.sources"],
                "instructions": instructions,
                "input": prompt,
                "store": False,
            },
        )
    else:
        provider = {"provider": "codex-cli"}
        response = codex(instructions, prompt, output)
    write_json(output / "search_response.json", response)
    candidates, notes = candidates_from_response(response)
    write_json(output / "candidates.json", {"candidates": candidates, "notes": notes})
    metadata = {
        **provider,
        "candidates": "candidates.json",
        "candidate_count": len(candidates),
    }
    candidates = rank_candidates(prompt, candidates)
    write_json(
        output / "candidates.json",
        {
            "candidates": candidates,
            "notes": notes,
            "scoring": "0.55 action + 0.20 objects + 0.15 framing + 0.10 contacts; source-description estimates",
        },
    )
    attempts = []
    for index, row in enumerate(candidates[: config.get("download_top_k", 5)]):
        target = output / f"source_{index:02d}.mp4"
        try:
            media = commons_media(row["url"], request=request)
            if media:
                url, license_info = media
                download(url, target)
            elif config.get("allow_public_downloads", False):
                license_info = {"status": "not_verified; source terms apply"}
                public_download(row["url"], target)
            else:
                continue
            from ..artifacts import probe

            probe(target)
            return target, metadata | {
                "source": row,
                "license": license_info,
                "match_score": row["match_score"],
                "score_basis": row["score_basis"],
                "partial_match": bool(row.get("unverified")),
                "download_attempts": attempts,
            }
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
            attempts.append({"url": row["url"], "error": f"{type(error).__name__}: {error}"})
    write_json(output / "download_attempts.json", attempts)
    return None, metadata | {
        "download_attempts": attempts,
        "best_candidate": candidates[0] if candidates else None,
    }


def rank_candidates(prompt, candidates):
    weights = {"action": 0.55, "objects": 0.20, "framing": 0.15, "contacts": 0.10}
    for row in candidates:
        scores = row.get("scores", {})
        valid = isinstance(scores, dict) and all(
            isinstance(scores.get(k), (int, float)) and 0 <= scores[k] <= 100 for k in weights
        )
        if valid:
            row["match_score"] = round(sum(weights[k] * scores[k] for k in weights), 2)
            row["score_basis"] = "model_estimate_from_cited_source; not visual verification"
        else:
            words = set(re.findall(r"[a-z]{3,}", prompt.lower())) - {
                "the",
                "and",
                "with",
                "person",
                "video",
            }
            text = (row.get("title", "") + " " + row.get("why", "")).lower()
            row["match_score"] = round(
                100 * sum(word in text for word in words) / max(1, len(words)), 2
            )
            row["score_basis"] = "keyword_overlap_fallback; not visual verification"
    return sorted(candidates, key=lambda r: r["match_score"], reverse=True)


def public_download(url, target):
    # Only public extractor access. No cookies, DRM, login or paid-media bypass.
    import sys

    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--no-progress",
        "--socket-timeout",
        "20",
        "--retries",
        "1",
        "--max-filesize",
        "300M",
        "--merge-output-format",
        "mp4",
        "-f",
        "best[ext=mp4]/best",
        "-o",
        str(target),
        url,
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=90)
    if result.returncode or not target.is_file():
        raise RuntimeError("Public source download unavailable: " + result.stderr[-400:])
