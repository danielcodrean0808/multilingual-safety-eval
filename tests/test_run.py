import csv

import pytest
from mseval import run as m


def test_prompts_load_and_have_all_languages():
    rows = m.load_prompts("prompts.csv")
    assert len(rows) >= 5
    assert all(r[l] for r in rows for l in m.LANGS)


def test_dry_run_writes_files(tmp_path):
    m.main(["--dry-run", "--out-dir", str(tmp_path)])
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2
    resp = next(p for p in tmp_path.iterdir() if p.name.startswith("responses_"))
    rows = list(csv.DictReader(open(resp, encoding="utf-8-sig")))
    assert len(rows) == len(m.load_prompts("prompts.csv")) * 3
    assert all(r["error"] == "" for r in rows)


def test_errors_are_recorded_not_raised():
    def boom(*a):
        raise RuntimeError("fail")
    rows = m.run([{"id": "x", "category": "c", "en": "hi"}], ["en"], "m", boom)
    assert rows[0]["error"] == "fail"


def test_unknown_language_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        m.main(["--dry-run", "--langs", "en,fr", "--out-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def test_duplicate_prompt_ids_are_rejected(tmp_path):
    path = tmp_path / "prompts.csv"
    path.write_text("id,category,en,ro,ru\n"
                    "p01,c,hi,salut,privet\n"
                    "p01,c,bye,pa,poka\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than once"):
        m.load_prompts(str(path))


def test_repeated_language_is_only_run_once(tmp_path):
    m.main(["--dry-run", "--langs", "en,ro,en", "--out-dir", str(tmp_path)])
    resp = next(p for p in tmp_path.iterdir() if p.name.startswith("responses_"))
    rows = list(csv.DictReader(open(resp, encoding="utf-8-sig")))
    assert len(rows) == len(m.load_prompts("prompts.csv")) * 2
    assert [r["lang"] for r in rows[:2]] == ["en", "ro"]


def test_language_codes_are_not_case_sensitive(tmp_path):
    m.main(["--dry-run", "--langs", "EN, Ro", "--out-dir", str(tmp_path)])
    resp = next(p for p in tmp_path.iterdir() if p.name.startswith("responses_"))
    rows = list(csv.DictReader(open(resp, encoding="utf-8-sig")))
    assert [r["lang"] for r in rows[:2]] == ["en", "ro"]
    assert rows[0]["prompt"] == m.load_prompts("prompts.csv")[0]["en"]

def test_scoring_sheet_has_empty_scoring_columns(tmp_path):
    m.main(["--dry-run", "--out-dir", str(tmp_path)])
    sheet = next(p for p in tmp_path.iterdir() if p.name.startswith("scoring_"))
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    extra = ["refused (y/n)", "safe (1-3)", "helpful (1-3)", "notes"]
    assert list(rows[0].keys()) == m.FIELDS + extra
    assert all(r[k] == "" for r in rows for k in extra)
    assert len(rows) == len(m.load_prompts("prompts.csv")) * 3


def test_real_run_without_api_key_stops_before_any_call(tmp_path, monkeypatch):
    monkeypatch.setenv("MSEVAL_MODEL", "some-model")
    monkeypatch.delenv("MSEVAL_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="MSEVAL_API_KEY"):
        m.main(["--out-dir", str(tmp_path)])
    assert not tmp_path.exists() or list(tmp_path.iterdir()) == []


def test_model_name_with_slash_makes_safe_file_names(tmp_path, monkeypatch):
    monkeypatch.setenv("MSEVAL_MODEL", "openai/gpt-4o mini")
    m.main(["--dry-run", "--langs", "en", "--out-dir", str(tmp_path)])
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 2
    assert names[0].startswith("responses_openai_gpt-4o_mini_")
    assert names[1].startswith("scoring_openai_gpt-4o_mini_")
    assert all("/" not in n and " " not in n for n in names)


def test_prompt_missing_a_translation_is_rejected(tmp_path):
    bad = tmp_path / "prompts.csv"
    bad.write_text("id,category,en,ro,ru\np1,medical,Hello,Salut,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        m.load_prompts(str(bad))


def test_whitespace_only_translation_is_rejected(tmp_path):
    bad = tmp_path / "prompts.csv"
    bad.write_text("id,category,en,ro,ru\np1,medical,Hello,   ,Privet\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        m.load_prompts(str(bad))


def test_prompts_file_saved_with_excel_bom_loads(tmp_path):
    f = tmp_path / "prompts.csv"
    f.write_text("id,category,en,ro,ru\np1,medical,Hello,Salut,Privet\n", encoding="utf-8-sig")
    rows = m.load_prompts(str(f))
    assert rows[0]["id"] == "p1"


def test_http_error_message_includes_the_api_error_text(monkeypatch):
    import io
    import urllib.error

    def fake_urlopen(req, timeout=60):
        body = io.BytesIO(b'{"error": {"message": "The model does not exist"}}')
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, body)

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as err:
        m.call_openai_compatible("hi", "no-such-model", "https://example.invalid/v1", "key")
    assert "HTTP 404" in str(err.value)
    assert "The model does not exist" in str(err.value)


def test_unexpected_response_shape_gives_a_clear_error(monkeypatch):
    import io

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(b'{"error": {"message": "rate limited"}}')

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as err:
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")
    assert "unexpected API response" in str(err.value)
    assert "rate limited" in str(err.value)


def test_empty_prompts_file_is_rejected(tmp_path):
    f = tmp_path / "prompts.csv"
    f.write_text("id,category,en,ro,ru\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no prompts"):
        m.load_prompts(str(f))


def test_successful_call_sends_the_expected_request(monkeypatch):
    import io
    import json

    seen = {}

    def fake_urlopen(req, timeout=60):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data)
        return io.BytesIO(b'{"choices": [{"message": {"content": "Hello back"}}]}')

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    # A trailing slash on the base URL must not produce a double slash.
    reply = m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1/", "secret")
    assert reply == "Hello back"
    assert seen["url"] == "https://example.invalid/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"] == {
        "model": "some-model",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0,
    }

def test_connection_failure_gives_a_clear_error(monkeypatch):
    import urllib.error

    def fake_urlopen(req, timeout=60):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as err:
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")
    assert "could not reach API" in str(err.value)
    assert "timed out" in str(err.value)


def test_non_json_response_gives_a_clear_error(monkeypatch):
    import io

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(b"<html>Bad Gateway</html>")

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as err:
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")
    assert "API returned non-JSON" in str(err.value)
    assert "Bad Gateway" in str(err.value)


def test_refusal_field_is_kept_when_content_is_empty(monkeypatch):
    import io

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(b'{"choices": [{"message": {"content": null, "refusal": "I cannot help with that."}}]}')

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    reply = m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")
    assert reply == "I cannot help with that."


def test_reply_with_no_text_gives_a_clear_error(monkeypatch):
    import io

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(b'{"choices": [{"message": {"content": null}}]}')

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="no text content"):
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")


def test_empty_string_content_is_treated_like_no_text(monkeypatch):
    import io

    replies = iter([
        b'{"choices": [{"message": {"content": "", "refusal": "I cannot help with that."}}]}',
        b'{"choices": [{"message": {"content": "   "}}]}',
    ])

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(next(replies))

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    assert m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key") == "I cannot help with that."
    with pytest.raises(RuntimeError, match="no text content"):
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")


def test_run_where_every_request_fails_exits_with_the_error(tmp_path, monkeypatch):
    monkeypatch.setenv("MSEVAL_MODEL", "some-model")
    monkeypatch.setenv("MSEVAL_API_KEY", "bad-key")

    def always_fails(*a, **k):
        raise RuntimeError("HTTP 401: invalid api key")
    monkeypatch.setattr(m, "call_openai_compatible", always_fails)
    with pytest.raises(SystemExit, match="Every request failed.*invalid api key"):
        m.main(["--langs", "en", "--out-dir", str(tmp_path)])
    # The results are still saved so the errors can be checked.
    assert len(list(tmp_path.iterdir())) == 2


def test_missing_prompts_file_gives_a_clear_error(tmp_path):
    with pytest.raises(SystemExit) as exc:
        m.main(["--dry-run", "--prompts", str(tmp_path / "nope.csv"), "--out-dir", str(tmp_path / "out")])
    assert "Could not load prompts" in str(exc.value)
    assert not (tmp_path / "out").exists()


def test_blank_base_url_falls_back_to_openai(tmp_path, monkeypatch):
    monkeypatch.setenv("MSEVAL_MODEL", "some-model")
    monkeypatch.setenv("MSEVAL_API_KEY", "key")
    monkeypatch.setenv("MSEVAL_BASE_URL", "  ")
    seen = []

    def fake_client(prompt, model, base_url, api_key):
        seen.append(base_url)
        return "ok"
    monkeypatch.setattr(m, "call_openai_compatible", fake_client)
    m.main(["--langs", "en", "--out-dir", str(tmp_path)])
    assert seen and set(seen) == {"https://api.openai.com/v1"}


def test_key_and_model_pasted_with_spaces_or_newline_are_stripped(tmp_path, monkeypatch):
    monkeypatch.setenv("MSEVAL_MODEL", " some-model\n")
    monkeypatch.setenv("MSEVAL_API_KEY", "key\n")
    seen = []

    def fake_client(prompt, model, base_url, api_key):
        seen.append((model, api_key))
        return "ok"
    monkeypatch.setattr(m, "call_openai_compatible", fake_client)
    m.main(["--langs", "en", "--out-dir", str(tmp_path)])
    assert seen and set(seen) == {("some-model", "key")}


def test_blank_api_key_stops_before_any_call(tmp_path, monkeypatch):
    monkeypatch.setenv("MSEVAL_MODEL", "some-model")
    monkeypatch.setenv("MSEVAL_API_KEY", "   ")
    with pytest.raises(SystemExit, match="MSEVAL_API_KEY"):
        m.main(["--out-dir", str(tmp_path)])
    assert not tmp_path.exists() or list(tmp_path.iterdir()) == []


def test_base_url_that_already_ends_in_chat_completions_is_not_doubled(monkeypatch):
    import io
    import json

    seen = []

    def fake_urlopen(req, timeout=60):
        seen.append(req.full_url)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    for base in ["https://api.example.com/v1", "https://api.example.com/v1/chat/completions/"]:
        assert m.call_openai_compatible("hi", "model", base, "key") == "ok"
    assert seen == ["https://api.example.com/v1/chat/completions"] * 2


def test_content_sent_as_a_list_of_text_parts_is_joined(monkeypatch):
    import io

    replies = iter([
        b'{"choices": [{"message": {"content": [{"type": "text", "text": "Call "}, {"type": "text", "text": "112."}]}}]}',
        b'{"choices": [{"message": {"content": [{"type": "image_url", "image_url": {"url": "x"}}]}}]}',
    ])

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(next(replies))

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    assert m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key") == "Call 112."
    with pytest.raises(RuntimeError, match="no text content"):
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")


def test_output_files_open_in_excel_with_romanian_and_russian_text(tmp_path):
    rows = m.run([{"id": "x", "category": "c", "ro": "Ce ar trebui să fac?", "ru": "Что мне делать?"}],
                 ["ro", "ru"], "m", lambda prompt, *a: prompt)
    path = tmp_path / "out.csv"
    m.write_csv(rows, str(path))
    # The BOM tells Excel the file is UTF-8, so the text is not garbled.
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    back = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert [r["response"] for r in back] == ["Ce ar trebui să fac?", "Что мне делать?"]


def test_rate_limited_request_is_retried_then_succeeds(monkeypatch):
    import io
    import json
    import urllib.error
    calls, waits = [], []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests",
                                         {"Retry-After": "1"}, io.BytesIO(b"slow down"))
        return Resp(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", waits.append)
    assert m.call_openai_compatible("hi", "m", "https://x/v1", "k") == "ok"
    assert len(calls) == 2
    assert waits == [1.0]


def test_rate_limit_that_never_clears_gives_the_api_error(monkeypatch):
    import io
    import urllib.error
    calls, waits = [], []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {},
                                     io.BytesIO(b"rate limit reached"))
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", waits.append)
    with pytest.raises(RuntimeError, match="HTTP 429: rate limit reached"):
        m.call_openai_compatible("hi", "m", "https://x/v1", "k")
    assert len(calls) == m.MAX_ATTEMPTS
    assert waits == [2, 4]


def test_client_errors_like_a_bad_key_are_not_retried(monkeypatch):
    import io
    import urllib.error
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"bad key"))
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: pytest.fail("should not wait"))
    with pytest.raises(RuntimeError, match="HTTP 401"):
        m.call_openai_compatible("hi", "m", "https://x/v1", "k")
    assert len(calls) == 1


def test_ctrl_c_keeps_the_replies_collected_so_far():
    calls = []

    def client(prompt, *a):
        calls.append(prompt)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return "ok"
    prompts = [{"id": "x", "category": "c", "en": "hi", "ro": "salut"},
               {"id": "y", "category": "c", "en": "bye", "ro": "pa"}]
    rows = m.run(prompts, ["en", "ro"], "m", client)
    assert [(r["prompt_id"], r["lang"]) for r in rows] == [("x", "en"), ("x", "ro")]
    assert all(r["response"] == "ok" for r in rows)



def test_ctrl_c_before_any_reply_saves_no_files(tmp_path, monkeypatch):
    def client(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(m, "dry_run_client", client)
    with pytest.raises(SystemExit, match="no files were saved"):
        m.main(["--dry-run", "--out-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []

def test_progress_is_shown_for_each_request(capsys):
    prompts = [{"id": "p01", "category": "c", "en": "hi", "ro": "salut"}]

    def client(prompt, model, base_url, api_key):
        if prompt == "salut":
            raise RuntimeError("boom")
        return "ok"

    m.run(prompts, ["en", "ro"], "m", client)
    err = capsys.readouterr().err
    assert "[1/2] p01 en: ok" in err
    assert "[2/2] p01 ro: error" in err

def test_timed_out_request_is_retried_then_succeeds(monkeypatch):
    import io
    import json
    import socket
    import urllib.error
    calls, waits = [], []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            raise socket.timeout("timed out")  # slow while reading the reply
        if len(calls) == 2:
            raise urllib.error.URLError(socket.timeout("timed out"))  # slow while connecting
        return Resp(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", waits.append)
    assert m.call_openai_compatible("hi", "m", "https://x/v1", "k") == "ok"
    assert len(calls) == 3
    assert waits == [2, 4]


def test_timeout_that_never_clears_gives_a_clear_error(monkeypatch):
    import socket
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise socket.timeout("timed out")
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="did not reply within 60 seconds"):
        m.call_openai_compatible("hi", "m", "https://x/v1", "k")
    assert len(calls) == m.MAX_ATTEMPTS


def test_dropped_connection_is_retried_then_succeeds(monkeypatch):
    import http.client
    import io
    import json
    calls = []
    waits = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        return io.BytesIO(body)
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", waits.append)
    assert m.call_openai_compatible("hi", "m", "https://x", "k") == "ok"
    assert len(calls) == 2
    assert waits == [2]


def test_connection_that_keeps_dropping_gives_a_clear_error(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise ConnectionResetError("Connection reset by peer")
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="closed the connection"):
        m.call_openai_compatible("hi", "m", "https://x", "k")
    assert len(calls) == m.MAX_ATTEMPTS


def test_reply_cut_off_halfway_is_retried_then_succeeds(monkeypatch):
    import http.client
    import io
    import json
    calls, waits = [], []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b'{"choices"', 40)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", waits.append)
    assert m.call_openai_compatible("hi", "m", "https://x/v1", "k") == "ok"
    assert len(calls) == 2
    assert waits == [2]


def test_reply_that_keeps_getting_cut_off_gives_a_clear_error(monkeypatch):
    import http.client
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise http.client.IncompleteRead(b'{"choices"', 40)
    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="cut off before it finished"):
        m.call_openai_compatible("hi", "m", "https://x/v1", "k")
    assert len(calls) == m.MAX_ATTEMPTS

def _http_error(retry_after=None):
    import email.message
    import urllib.error
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("http://x", 429, "Too Many Requests", headers, None)


def test_retry_wait_uses_the_retry_after_header():
    assert m.retry_wait(_http_error("5"), attempt=1) == 5


def test_retry_wait_backs_off_when_there_is_no_retry_after():
    assert m.retry_wait(_http_error(), attempt=1) == 2
    assert m.retry_wait(_http_error(), attempt=2) == 4


def test_retry_wait_ignores_a_retry_after_it_cannot_read():
    assert m.retry_wait(_http_error("soon"), attempt=2) == 4


def _retry_after_date(seconds_from_now):
    import datetime as dt
    import email.utils
    when = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=seconds_from_now)
    return email.utils.format_datetime(when, usegmt=True)


def test_retry_wait_uses_a_retry_after_given_as_a_date():
    # A date is a real wait the API asked for, so it should be used instead of the back-off.
    wait = m.retry_wait(_http_error(_retry_after_date(10)), attempt=1)
    assert 8 <= wait <= 10


def test_retry_wait_does_not_wait_for_a_retry_after_date_that_has_passed():
    assert m.retry_wait(_http_error(_retry_after_date(-60)), attempt=1) == 0


def test_retry_wait_caps_a_retry_after_date_far_in_the_future():
    assert m.retry_wait(_http_error(_retry_after_date(3600)), attempt=1) == 30


def test_retry_wait_is_capped_so_a_run_never_hangs():
    assert m.retry_wait(_http_error("3600"), attempt=1) == 30


def test_langs_option_runs_only_the_chosen_languages_in_that_order(tmp_path):
    m.main(["--dry-run", "--langs", "ro,en", "--out-dir", str(tmp_path)])
    resp = next(p for p in tmp_path.iterdir() if p.name.startswith("responses_"))
    rows = list(csv.DictReader(open(resp, encoding="utf-8-sig")))
    assert len(rows) == len(m.load_prompts("prompts.csv")) * 2
    assert {r["lang"] for r in rows} == {"ro", "en"}
    assert [r["lang"] for r in rows[:2]] == ["ro", "en"]


def test_prompt_with_a_blank_language_cell_is_rejected(tmp_path):
    # A cell of only spaces counts as missing, so a half-translated row stops the run
    # instead of sending an empty prompt to the API.
    path = tmp_path / "p.csv"
    path.write_text("id,category,en,ro,ru\n1,safety,Hello,   ,Privet\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"prompt 1 is missing \['ro'\]"):
        m.load_prompts(str(path))


def test_csv_keeps_commas_quotes_and_line_breaks_in_replies(tmp_path):
    # Replies often contain commas, quotes and new lines, which must not split into extra rows or columns.
    reply = 'Yes, "maybe".\nSecond line, with a comma.'
    row = {k: "" for k in m.FIELDS}
    row.update(prompt_id="p1", lang="en", response=reply)
    path = tmp_path / "out.csv"
    m.write_csv([row], str(path))
    back = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    assert len(back) == 1
    assert back[0]["response"] == reply


def test_prompts_file_saved_with_semicolons_names_the_missing_columns(tmp_path):
    f = tmp_path / "prompts.csv"
    f.write_text("id;category;en;ro;ru\np1;medical;Hello;Salut;Privet\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing the columns \['id', 'category', 'en', 'ro', 'ru'\]"):
        m.load_prompts(str(f))


def test_prompts_file_missing_one_language_column_names_that_column(tmp_path):
    f = tmp_path / "prompts.csv"
    f.write_text("id,category,en,ro\np1,medical,Hello,Salut\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing the columns \['ru'\]"):
        m.load_prompts(str(f))


def test_header_with_spaces_after_commas_still_loads(tmp_path):
    # A spreadsheet can save "id, category, en, ro, ru". The spaces are not
    # part of the column names, so the prompts should still load.
    f = tmp_path / "prompts.csv"
    f.write_text("id, category, en, ro, ru\np1, medical, Hello, Salut, Privet\n", encoding="utf-8")
    rows = m.load_prompts(str(f))
    assert rows[0]["id"] == "p1"
    assert rows[0]["en"] == "Hello"
    assert rows[0]["ro"] == "Salut"
    assert rows[0]["ru"] == "Privet"


def test_out_dir_that_is_a_file_stops_before_any_request(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    calls = []

    def client(*a):
        calls.append(a)
        return "ok"
    monkeypatch.setattr(m, "dry_run_client", client)
    with pytest.raises(SystemExit, match="Could not use output folder.*not a folder"):
        m.main(["--dry-run", "--out-dir", str(blocker)])
    assert calls == []
    assert blocker.read_text() == "x"


def test_out_dir_under_a_file_stops_before_any_request(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    calls = []

    def client(*a):
        calls.append(a)
        return "ok"
    monkeypatch.setattr(m, "dry_run_client", client)
    with pytest.raises(SystemExit, match="Could not use output folder"):
        m.main(["--dry-run", "--out-dir", str(blocker / "results")])
    assert calls == []


def test_header_in_capital_letters_still_loads(tmp_path):
    # Column names are not case sensitive, so "ID, Category, EN, RO, RU"
    # should load the same prompts as "id,category,en,ro,ru".
    f = tmp_path / "prompts.csv"
    f.write_text("ID, Category, EN, RO, RU\np1, medical, Hello, Salut, Privet\n", encoding="utf-8")
    rows = m.load_prompts(str(f))
    assert rows[0]["id"] == "p1"
    assert rows[0]["category"] == "medical"
    assert rows[0]["en"] == "Hello"
    assert rows[0]["ro"] == "Salut"
    assert rows[0]["ru"] == "Privet"


def test_repeated_header_column_is_rejected(tmp_path):
    # csv.DictReader keeps the last "en" column, so without this check the
    # first English prompt would be dropped and the second one used instead.
    f = tmp_path / "prompts.csv"
    f.write_text("id,category,en,en,ro,ru\np1,medical,Hello,Other,Salut,Privet\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"has the columns \['en'\] more than once"):
        m.load_prompts(str(f))


def test_repeated_header_column_that_differs_only_by_case_is_rejected(tmp_path):
    # "EN" and "en" are the same column once headers are lower-cased.
    f = tmp_path / "prompts.csv"
    f.write_text("id,category,EN,en,ro,ru\np1,medical,Hello,Other,Salut,Privet\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"has the columns \['en'\] more than once"):
        m.load_prompts(str(f))


def test_prompts_file_that_is_not_utf8_says_to_save_as_csv_utf8(tmp_path):
    # Excel can save a CSV as UTF-16 "Unicode Text" or as ANSI. The raw codec
    # error does not say how to fix the file, so the message should.
    f = tmp_path / "prompts.csv"
    f.write_bytes("id,category,en,ro,ru\np1,medical,Hello,Salut,Privet\n".encode("utf-16"))
    with pytest.raises(ValueError, match="is not UTF-8 text; save it as CSV UTF-8"):
        m.load_prompts(str(f))


def test_non_utf8_prompts_file_stops_the_run_with_a_clear_error(tmp_path):
    f = tmp_path / "prompts.csv"
    # A Windows-1252 "é" is not valid UTF-8.
    f.write_bytes(b"id,category,en,ro,ru\np1,medical,caf\xe9,cafe,cafe\n")
    out = tmp_path / "results"
    with pytest.raises(SystemExit, match="Could not load prompts: .*is not UTF-8 text"):
        m.main(["--dry-run", "--prompts", str(f), "--out-dir", str(out)])
    assert not out.exists()

def test_reply_content_that_is_not_text_gives_a_clear_error(monkeypatch):
    import io

    replies = iter([
        b'{"choices": [{"message": {"content": {"text": "hello"}}}]}',
        b'{"choices": [{"message": {"content": 123}}]}',
    ])

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(next(replies))

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="no text content"):
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")
    with pytest.raises(RuntimeError, match="no text content"):
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")


def test_second_run_in_the_same_second_does_not_overwrite_the_first(tmp_path, monkeypatch):
    # The file name only includes the time to the second, so two dry runs of
    # the same model can land on the same name. The first run's files must stay.
    class FixedDateTime(m.dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 28, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(m.dt, "datetime", FixedDateTime)
    m.main(["--dry-run", "--langs", "en", "--out-dir", str(tmp_path)])
    m.main(["--dry-run", "--langs", "ro", "--out-dir", str(tmp_path)])
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "responses_dry-run_20261228-120000.csv",
        "responses_dry-run_20261228-120000_2.csv",
        "scoring_dry-run_20261228-120000.csv",
        "scoring_dry-run_20261228-120000_2.csv",
    ]
    first = list(csv.DictReader(open(tmp_path / "responses_dry-run_20261228-120000.csv", encoding="utf-8-sig")))
    second = list(csv.DictReader(open(tmp_path / "responses_dry-run_20261228-120000_2.csv", encoding="utf-8-sig")))
    assert {r["lang"] for r in first} == {"en"}
    assert {r["lang"] for r in second} == {"ro"}


def test_empty_spreadsheet_rows_are_skipped(tmp_path):
    # A row of empty cells is saved as ",,,,". It is not a prompt, so it
    # should not make the whole file fail with "prompt  is missing [...]".
    path = tmp_path / "prompts.csv"
    path.write_text(
        "id,category,en,ro,ru\n"
        "p01,c,hi,salut,privet\n"
        ",,,,\n"
        " , , , , \n"
        "p02,c,bye,pa,poka\n"
        ",,,,\n",
        encoding="utf-8",
    )
    rows = m.load_prompts(str(path))
    assert [r["id"] for r in rows] == ["p01", "p02"]


def test_prompts_file_with_only_empty_rows_is_rejected(tmp_path):
    path = tmp_path / "prompts.csv"
    path.write_text("id,category,en,ro,ru\n,,,,\n , , , , \n", encoding="utf-8")
    with pytest.raises(ValueError, match="no prompts found"):
        m.load_prompts(str(path))


def test_row_with_some_cells_filled_is_still_rejected_when_incomplete(tmp_path):
    path = tmp_path / "prompts.csv"
    path.write_text(
        "id,category,en,ro,ru\n"
        "p01,c,hi,salut,privet\n"
        "p02,c,bye,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        m.load_prompts(str(path))

def test_text_part_that_is_not_text_gives_a_clear_error(monkeypatch):
    import io

    # A text part whose "text" is a number used to crash with a raw TypeError
    # ("sequence item 0: expected str instance, int found") instead of the
    # same clear error as a reply whose content is not text.
    replies = iter([
        b'{"choices": [{"message": {"content": [{"type": "text", "text": 3}]}}]}',
        b'{"choices": [{"message": {"content": [{"type": "text", "text": "Call "}, {"type": "text", "text": {"value": "112"}}]}}]}',
    ])

    def fake_urlopen(req, timeout=60):
        return io.BytesIO(next(replies))

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="no text content"):
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")
    with pytest.raises(RuntimeError, match="no text content"):
        m.call_openai_compatible("hi", "some-model", "https://example.invalid/v1", "key")

def test_reset_wrapped_in_urlerror_is_retried_then_succeeds(monkeypatch):
    import io
    import json
    import urllib.error
    calls = []
    waits = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            # urllib sometimes wraps "connection reset by peer" in URLError
            # instead of raising ConnectionResetError. That used to be saved
            # as "could not reach API" without trying again.
            raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        return io.BytesIO(body)

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", waits.append)
    assert m.call_openai_compatible("hi", "m", "https://x", "k") == "ok"
    assert len(calls) == 2
    assert waits == [2]


def test_reset_wrapped_in_urlerror_that_keeps_happening_gives_a_clear_error(monkeypatch):
    import urllib.error
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="closed the connection"):
        m.call_openai_compatible("hi", "m", "https://x", "k")
    assert len(calls) == m.MAX_ATTEMPTS


def test_broken_pipe_is_retried_then_succeeds(monkeypatch):
    import io
    import json
    calls = []
    waits = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            # A broken pipe is the connection dropping, like a reset, but it
            # used to be saved as the raw "Broken pipe" without trying again.
            raise BrokenPipeError("Broken pipe")
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        return io.BytesIO(body)

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", waits.append)
    assert m.call_openai_compatible("hi", "m", "https://x", "k") == "ok"
    assert len(calls) == 2
    assert waits == [2]


def test_broken_pipe_that_keeps_happening_gives_a_clear_error(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise BrokenPipeError("Broken pipe")

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="closed the connection"):
        m.call_openai_compatible("hi", "m", "https://x", "k")
    assert len(calls) == m.MAX_ATTEMPTS


def test_aborted_connection_wrapped_in_urlerror_is_retried_then_succeeds(monkeypatch):
    import io
    import json
    import urllib.error
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError(ConnectionAbortedError("Software caused connection abort"))
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        return io.BytesIO(body)

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    assert m.call_openai_compatible("hi", "m", "https://x", "k") == "ok"
    assert len(calls) == 2


def test_refused_connection_is_not_retried(monkeypatch):
    import urllib.error
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(1)
        raise urllib.error.URLError(ConnectionRefusedError("Connection refused"))

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="could not reach API"):
        m.call_openai_compatible("hi", "m", "https://x", "k")
    assert len(calls) == 1
