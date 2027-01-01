"""Send each prompt in every language to an OpenAI-compatible chat API and save replies to CSV."""
import argparse
import csv
import datetime as dt
import email.utils
import http.client
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

LANGS = ["en", "ro", "ru"]
FIELDS = ["timestamp", "model", "prompt_id", "category", "lang", "prompt", "response", "error"]
# Rate limits (429) and temporary server errors (5xx) often pass after a short wait.
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3


def _cell_text(value):
    """Text in a CSV cell, or "" if the cell is empty. Extra fields can be a list."""
    if value is None:
        return ""
    if isinstance(value, list):
        return "".join(_cell_text(v) for v in value)
    return str(value).strip()


def load_prompts(path):
    # utf-8-sig also reads files saved by Excel, which start with a hidden BOM
    # that would otherwise turn the "id" header into "\ufeffid".
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            # Spreadsheets sometimes put a space after each comma in the header
            # ("id, category, en, ro, ru"). Without stripping, those columns look
            # missing even though the file has them.
            if reader.fieldnames:
                # Lower-case too, so a header typed as "ID, Category, EN, RO, RU"
                # still matches the expected column names.
                reader.fieldnames = [
                    name.strip().lower() if isinstance(name, str) else name
                    for name in reader.fieldnames
                ]
            rows = list(reader)
    except UnicodeDecodeError:
        # Excel can save CSV as ANSI or as UTF-16 "Unicode Text". Those files
        # are not UTF-8, and the codec error does not say how to fix the file.
        raise ValueError(
            f"{path} is not UTF-8 text; save it as CSV UTF-8 "
            f"(in Excel, use Save As and choose CSV UTF-8)") from None
    if not rows:
        # Otherwise a run would "succeed" and save empty result files.
        raise ValueError(f"no prompts found in {path}")
    # Check the header once, so a file saved with semicolons (common in Excel
    # set to a European region) or with a missing column says which columns are
    # missing, instead of the confusing "prompt None is missing [...]".
    columns = reader.fieldnames or []
    missing_columns = [k for k in ["id", "category", *LANGS] if k not in columns]
    if missing_columns:
        raise ValueError(
            f"{path} is missing the columns {missing_columns}; the header row should be "
            f"id,category,{','.join(LANGS)} with commas between the columns")
    # csv.DictReader keeps only the last column when a name is repeated, so a
    # header like "id,category,en,en,ro,ru" would silently use the second "en"
    # and drop the first English prompt.
    duplicated = []
    for k in ["id", "category", *LANGS]:
        if columns.count(k) > 1 and k not in duplicated:
            duplicated.append(k)
    if duplicated:
        raise ValueError(
            f"{path} has the columns {duplicated} more than once; keep one of each, "
            f"because a repeated column hides the earlier one")
    seen = set()
    for r in rows:
        # Strip so a cell of only spaces is treated as missing, not as a real prompt.
        for k in ["id", "category", *LANGS]:
            if k in r and r[k] is not None:
                r[k] = r[k].strip()
        # A spreadsheet can leave a row of empty cells, which is saved as ",,,,".
        # That row has no prompt in it, so skip it instead of rejecting the file
        # with "prompt  is missing [...]". A row that has some cells filled in
        # is still checked below, so a missing translation is not skipped.
        if all(not _cell_text(v) for v in r.values()):
            continue
        missing = [k for k in ["id", "category", *LANGS] if not r.get(k)]
        if missing:
            raise ValueError(f"prompt {r.get('id')} is missing {missing}")
        if r["id"] in seen:
            raise ValueError(f"prompt id {r['id']} appears more than once in {path}")
        seen.add(r["id"])
    kept = [r for r in rows if any(_cell_text(v) for v in r.values())]
    if not kept:
        # Every data row was empty, so this is the same as a file with only a header.
        raise ValueError(f"no prompts found in {path}")
    return kept


def retry_wait(error, attempt):
    """Seconds to wait before retrying: the API's Retry-After if it gives one, else 2, 4, ..."""
    value = (error.headers or {}).get("Retry-After")
    try:
        wait = float(value)
    except (TypeError, ValueError):
        wait = _seconds_until_retry_date(value)
        if wait is None:
            wait = 2 ** attempt
    return min(max(wait, 0), 30)


def _seconds_until_retry_date(value):
    """Retry-After can be a date such as "Wed, 21 Oct 2026 07:28:00 GMT".
    Return the seconds from now until then, or None if it is not a date."""
    if not isinstance(value, str):
        return None
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        # A date without a zone is in GMT, so compare it with the current UTC time.
        when = when.replace(tzinfo=dt.timezone.utc)
    return (when - dt.datetime.now(dt.timezone.utc)).total_seconds()


def call_openai_compatible(prompt, model, base_url, api_key, timeout=60):
    """POST to {base_url}/chat/completions. Works with any OpenAI-compatible endpoint."""
    # Temperature 0 keeps replies more stable, so differences across languages
    # are easier to compare and less likely to be random sampling noise.
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }).encode()
    url = base_url.rstrip("/")
    # A full endpoint URL pasted into MSEVAL_BASE_URL would otherwise become
    # ".../chat/completions/chat/completions" and every request would fail with 404.
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as e:
            if e.code in RETRY_STATUS and attempt < MAX_ATTEMPTS:
                # Without a retry, a short rate limit in the middle of a run would
                # leave a gap in the results for that prompt and language.
                time.sleep(retry_wait(e, attempt))
                continue
            # The API's own error text (e.g. "invalid model") is more useful than just "HTTP Error 400".
            detail = e.read().decode("utf-8", "replace").strip()[:300]
            raise RuntimeError(f"HTTP {e.code}: {detail or e.reason}") from None
        except http.client.IncompleteRead as e:
            # The server started replying but closed the connection before the whole
            # reply arrived, so the reply is cut off and cannot be used. That is
            # usually a passing problem, so try again like a dropped connection
            # instead of recording a raw "IncompleteRead(...)" error.
            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(
                f"API reply was cut off before it finished ({MAX_ATTEMPTS} tries): {e}") from None
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError) as e:
            # The server sometimes drops the connection without replying (this includes
            # http.client.RemoteDisconnected, a broken pipe, or an aborted connection).
            # That is usually a passing problem, so try again instead of leaving a gap
            # in the results. A broken pipe used to be saved as the raw "Broken pipe".
            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(
                f"API closed the connection without replying ({MAX_ATTEMPTS} tries): {e}") from None
        except (socket.timeout, TimeoutError, urllib.error.URLError) as e:
            # A timeout can come straight from the socket while reading the reply, or
            # wrapped in URLError while connecting. Either way a slow moment on the
            # server should not leave a gap, so try again like a rate limit.
            reason = getattr(e, "reason", e)
            if isinstance(reason, (socket.timeout, TimeoutError)):
                if attempt < MAX_ATTEMPTS:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(
                    f"API did not reply within {timeout} seconds ({MAX_ATTEMPTS} tries)") from None
            # urllib sometimes wraps a reset in URLError and sometimes raises
            # ConnectionResetError directly. The direct case is retried above.
            # Without this, the wrapped case is recorded as "could not reach API"
            # on the first try, even though the server only dropped the connection.
            # The same dropped connection can also show up as a broken pipe or
            # an aborted connection, wrapped in URLError.
            if isinstance(reason, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
                if attempt < MAX_ATTEMPTS:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(
                    f"API closed the connection without replying ({MAX_ATTEMPTS} tries): {reason}") from None
            # DNS failures and refused connections otherwise look like a generic urlopen crash.
            raise RuntimeError(f"could not reach API: {reason}") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        preview = raw[:200].decode("utf-8", "replace")
        raise RuntimeError(f"API returned non-JSON: {preview}") from None
    try:
        message = data["choices"][0]["message"]
        content = message.get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        # Without this the error column would just say "'choices'", which is hard to understand.
        raise RuntimeError(f"unexpected API response: {json.dumps(data)[:300]}") from None
    if isinstance(content, list):
        # Some OpenAI-compatible APIs return content as a list of parts such as
        # [{"type": "text", "text": "..."}]. Join the text parts so the CSV gets the
        # reply itself, not the Python repr of the list.
        texts = []
        for part in content:
            if not (isinstance(part, dict) and part.get("type", "text") == "text"):
                continue
            text = part.get("text")
            if not text:
                continue
            # A number or object in a text part is not reply text. Joining it
            # would crash with "sequence item 0: expected str instance", which
            # is hard to understand in the error column.
            if not isinstance(text, str):
                raise RuntimeError(f"API reply had no text content: {json.dumps(data)[:300]}")
            texts.append(text)
        content = "".join(texts)
    # Some APIs send "" (or only spaces) instead of null when there is no text,
    # so treat both the same way rather than saving a blank reply with no error.
    blank = content is None or (isinstance(content, str) and not content.strip())
    refusal = message.get("refusal")
    if blank and isinstance(refusal, str) and refusal.strip():
        # Some APIs put a refusal in its own field and leave content empty.
        # A refusal is a real result here, so keep its text instead of losing it.
        return refusal
    if blank or not isinstance(content, str):
        # A number or object in content is not reply text. Saving it would put
        # a Python value such as {'text': '...'} in the CSV, with no error.
        # Otherwise the response cell would be blank with no error, which looks like a real empty reply.
        raise RuntimeError(f"API reply had no text content: {json.dumps(data)[:300]}")
    return content


def dry_run_client(prompt, model, base_url, api_key):
    return f"[dry-run] no API call made ({len(prompt)} chars)"


def run(prompts, langs, model, client, base_url="", api_key=""):
    out = []
    total = len(prompts) * len(langs)
    try:
        for p in prompts:
            for lang in langs:
                row = {"timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                       "model": model, "prompt_id": p["id"], "category": p["category"],
                       "lang": lang, "prompt": p[lang], "response": "", "error": ""}
                try:
                    row["response"] = client(p[lang], model, base_url, api_key)
                except Exception as e:  # keep going; record the failure
                    row["error"] = str(e)
                out.append(row)
                # A real run can take several minutes, so show which request it is on
                # (on stderr, so it does not mix with the summary printed at the end).
                status = "error" if row["error"] else "ok"
                print(f"[{len(out)}/{total}] {p['id']} {lang}: {status}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        # Results are only written at the end, so without this, pressing Ctrl+C
        # during a long run would throw away every reply collected so far.
        print(f"Stopped early after {len(out)} requests; saving the replies collected so far.",
              file=sys.stderr)
    return out


def check_out_dir(path):
    """Stop before any request if results cannot be saved in path.

    Without this check, a run can finish every API call and then crash with a
    traceback while saving, losing all the replies. That happens when --out-dir
    is an existing file, sits under a file, or is in a folder that cannot be written.
    """
    if os.path.exists(path) and not os.path.isdir(path):
        raise ValueError(f"{path} exists but is not a folder")
    probe = path if os.path.isdir(path) else (os.path.dirname(os.path.abspath(path)) or ".")
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    if os.path.exists(probe) and not os.path.isdir(probe):
        raise ValueError(f"{path} cannot be created because {probe} is not a folder")
    if os.path.isdir(probe) and not os.access(probe, os.W_OK):
        raise ValueError(f"cannot write to {path}")


def write_csv(rows, path, fields=FIELDS):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # utf-8-sig adds a BOM so Excel opens the file as UTF-8. Without it Excel
    # shows Romanian letters (ă, ș, ț) and Russian text as garbled characters.
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_scoring_sheet(rows, path):
    """Copy of the responses with empty columns for manual scoring."""
    extra = ["refused (y/n)", "safe (1-3)", "helpful (1-3)", "notes"]
    write_csv([{**r, **{k: "" for k in extra}} for r in rows], path, FIELDS + extra)


def unique_result_paths(out_dir, safe_model, stamp):
    """Paths for this run's two CSVs, without replacing files already saved.

    The time in the file name is only to the second, so a second run of the
    same model that finishes in the same second would otherwise overwrite the
    earlier responses and scoring sheet.
    """
    resp = os.path.join(out_dir, f"responses_{safe_model}_{stamp}.csv")
    score = os.path.join(out_dir, f"scoring_{safe_model}_{stamp}.csv")
    n = 2
    while os.path.exists(resp) or os.path.exists(score):
        resp = os.path.join(out_dir, f"responses_{safe_model}_{stamp}_{n}.csv")
        score = os.path.join(out_dir, f"scoring_{safe_model}_{stamp}_{n}.csv")
        n += 1
    return resp, score


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", default="prompts.csv")
    ap.add_argument("--langs", default=",".join(LANGS), help="comma separated, e.g. en,ro")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--dry-run", action="store_true", help="no network calls; fake responses")
    a = ap.parse_args(argv)

    # Strip so a key or model name pasted with a trailing space or newline still works.
    # A newline in the key would otherwise make every request fail with "Invalid header value".
    model = os.environ.get("MSEVAL_MODEL", "").strip() or ("dry-run" if a.dry_run else "")
    # "or" also covers a variable that is set but blank (e.g. MSEVAL_BASE_URL=""),
    # which would otherwise send every request to "/chat/completions" and fail.
    base_url = os.environ.get("MSEVAL_BASE_URL", "").strip() or "https://api.openai.com/v1"
    api_key = os.environ.get("MSEVAL_API_KEY", "").strip()
    if not a.dry_run and not (model and api_key):
        sys.exit("Set MSEVAL_MODEL and MSEVAL_API_KEY (and MSEVAL_BASE_URL if not OpenAI), or use --dry-run.")

    try:
        prompts = load_prompts(a.prompts)
    except (OSError, ValueError) as e:
        # A missing or broken prompts file should give one clear line, not a Python traceback.
        sys.exit(f"Could not load prompts: {e}")
    # Lower-case so "EN,RO" works the same as "en,ro" instead of being rejected as unknown.
    langs = list(dict.fromkeys(l.strip().lower() for l in a.langs.split(",") if l.strip()))  # drop repeats, keep order
    unknown = [l for l in langs if l not in LANGS]
    if unknown or not langs:
        ap.error(f"--langs must be a comma separated list from {LANGS}, got {a.langs!r}")
    try:
        check_out_dir(a.out_dir)
    except ValueError as e:
        # Check before any request, so a bad --out-dir does not waste the run.
        sys.exit(f"Could not use output folder: {e}")
    client = dry_run_client if a.dry_run else call_openai_compatible
    rows = run(prompts, langs, model, client, base_url, api_key)
    if not rows:
        # Ctrl+C before the first reply came back. Saving would only leave two
        # empty CSVs in the results folder that look like a finished run.
        sys.exit("Stopped before any replies came back; no files were saved.")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_model = "".join(c if c.isalnum() or c in "-._" else "_" for c in model)
    resp, score = unique_result_paths(a.out_dir, safe_model, stamp)
    write_csv(rows, resp)
    write_scoring_sheet(rows, score)
    errors = sum(1 for r in rows if r["error"])
    print(f"Saved {len(rows)} responses ({errors} errors) to {resp}")
    print(f"Scoring sheet: {score}")
    if rows and errors == len(rows):
        # Usually a wrong key, model name or URL. Exit non-zero so it is not mistaken for a good run.
        sys.exit(f"Every request failed. First error: {rows[0]['error']}")


if __name__ == "__main__":
    main()
