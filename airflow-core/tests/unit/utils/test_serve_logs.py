# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
from __future__ import annotations

import uuid
from datetime import timedelta
from pathlib import Path
from unittest import mock

import jwt
import pytest
import time_machine
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from airflow._shared.timezones import timezone
from airflow.api_fastapi.auth.tokens import JWTGenerator
from airflow.config_templates.airflow_local_settings import DEFAULT_LOGGING_CONFIG
from airflow.utils.serve_logs import create_app
from airflow.utils.serve_logs.log_server import JWTAuthStaticFiles, _limit_body_to_content_length

from tests_common.test_utils.config import conf_vars

LOG_DATA = "Airflow log data" * 20


@pytest.fixture
def client_without_config(tmp_path):
    with conf_vars(
        {
            ("logging", "base_log_folder"): tmp_path.as_posix(),
            ("api_auth", "jwt_leeyway"): "0",
        }
    ):
        app = create_app()
        yield TestClient(app)


@pytest.fixture
def client_with_config():
    with conf_vars(
        {
            (
                "logging",
                "logging_config_class",
            ): "airflow.config_templates.airflow_local_settings.DEFAULT_LOGGING_CONFIG",
            ("api_auth", "jwt_leeyway"): "0",
        }
    ):
        app = create_app()
        yield TestClient(app)


@pytest.fixture(params=["client_without_config", "client_with_config"])
def client(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
def sample_log(request, tmp_path):
    client = request.getfixturevalue("client")

    if client == request.getfixturevalue("client_without_config"):
        base_log_dir = tmp_path
    elif client == request.getfixturevalue("client_with_config"):
        base_log_dir = Path(DEFAULT_LOGGING_CONFIG["handlers"]["task"]["base_log_folder"])
    else:
        raise ValueError(f"Unknown client fixture: {client}")
    base_log_dir.mkdir(exist_ok=True, parents=True)
    f = base_log_dir.joinpath("sample.log")
    # Parallel test workers share the default log folder. Replace the file in one step, so that
    # a request from another worker never finds it empty.
    new_f = base_log_dir.joinpath(f"sample.log.{uuid.uuid4().hex}")
    new_f.write_text(LOG_DATA)
    new_f.replace(f)
    return f


@pytest.fixture
def jwt_generator(secret_key):
    return JWTGenerator(
        secret_key=secret_key,
        valid_for=5,
        audience="task-instance-logs",
    )


@pytest.fixture
def different_audience(secret_key):
    return JWTGenerator(
        secret_key=secret_key,
        valid_for=30,
        audience="different-audience",
    )


@pytest.mark.usefixtures("sample_log")
class TestServeLogs:
    def test_forbidden_no_auth(self, client: TestClient):
        assert client.get("/log/sample.log").status_code == 403

    def test_should_serve_file(self, client: TestClient, jwt_generator):
        response = client.get(
            "/log/sample.log",
            headers={
                "Authorization": jwt_generator.generate({"filename": "sample.log"}),
            },
        )
        assert response.text == LOG_DATA
        assert response.status_code == 200

    def test_forbidden_different_logname(self, client: TestClient, jwt_generator):
        response = client.get(
            "/log/sample.log",
            headers={
                "Authorization": jwt_generator.generate({"filename": "different.log"}),
            },
        )
        assert response.status_code == 403

    def test_forbidden_lstrip_character_overlap(self, client: TestClient, jwt_generator):
        # The request path and the JWT filename intersect on the set {/, l, o, g}:
        # str.lstrip("/log/") on "/log/log_sample.log" returns "_sample.log",
        # which would have matched the JWT, but StaticFiles serves "log_sample.log".
        # removeprefix preserves the literal prefix so the two paths agree.
        response = client.get(
            "/log/log_sample.log",
            headers={
                "Authorization": jwt_generator.generate({"filename": "_sample.log"}),
            },
        )
        assert response.status_code == 403

    def test_forbidden_expired(self, client: TestClient, jwt_generator):
        with time_machine.travel("2010-01-14"):
            token = jwt_generator.generate({"filename": "sample.log"})
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": token,
                },
            ).status_code
            == 403
        )

    def test_forbidden_future(self, client: TestClient, jwt_generator):
        with time_machine.travel(timezone.utcnow() + timedelta(seconds=3600)):
            token = jwt_generator.generate({"filename": "sample.log"})
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": token,
                },
            ).status_code
            == 403
        )

    def test_ok_with_short_future_skew(self, client: TestClient, jwt_generator):
        print(f"Ts= {timezone.utcnow().timestamp()}")
        with time_machine.travel(timezone.utcnow() + timedelta(seconds=1)):
            print(f"Ts with travvel = {timezone.utcnow().timestamp()}")
            token = jwt_generator.generate({"filename": "sample.log"})
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": token,
                },
            ).status_code
            == 200
        )

    def test_ok_with_short_past_skew(self, client: TestClient, jwt_generator):
        with time_machine.travel(timezone.utcnow() - timedelta(seconds=31)):
            token = jwt_generator.generate({"filename": "sample.log"})
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": token,
                },
            ).status_code
            == 200
        )

    def test_forbidden_with_long_future_skew(self, client: TestClient, jwt_generator):
        with time_machine.travel(timezone.utcnow() + timedelta(seconds=40)):
            token = jwt_generator.generate({"filename": "sample.log"})
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": token,
                },
            ).status_code
            == 403
        )

    def test_forbidden_with_long_past_skew(self, client: TestClient, jwt_generator):
        with time_machine.travel(timezone.utcnow() - timedelta(seconds=40)):
            token = jwt_generator.generate({"filename": "sample.log"})
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": token,
                },
            ).status_code
            == 403
        )

    def test_wrong_audience(self, client: TestClient, different_audience):
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": different_audience.generate({"filename": "sample.log"}),
                },
            ).status_code
            == 403
        )

    @pytest.mark.parametrize("claim_to_remove", ["iat", "exp", "nbf", "aud"])
    def test_missing_claims(self, claim_to_remove: str, client: TestClient, secret_key):
        jwt_dict = {
            "aud": "task-instance-logs",
            "iat": timezone.utcnow(),
            "nbf": timezone.utcnow(),
            "exp": timezone.utcnow() + timedelta(seconds=30),
        }
        del jwt_dict[claim_to_remove]
        jwt_dict.update({"filename": "sample.log"})
        token = jwt.encode(
            jwt_dict,
            secret_key,
            algorithm="HS512",
        )
        assert (
            client.get(
                "/log/sample.log",
                headers={
                    "Authorization": token,
                },
            ).status_code
            == 403
        )


@mock.patch.object(JWTAuthStaticFiles, "lookup_path", autospec=True)
def test_should_serve_declared_length_when_file_grows(
    mock_lookup_path, client_without_config: TestClient, jwt_generator, tmp_path
):
    growing_log = tmp_path / "growing.log"
    growing_log.write_text(LOG_DATA)

    def lookup_path_then_append(static_files, path):
        # The size found here becomes Content-Length. A running task appends after that.
        found = StaticFiles.lookup_path(static_files, path)
        with growing_log.open("a") as log_file:
            log_file.write("a later line\n")
        return found

    mock_lookup_path.side_effect = lookup_path_then_append

    response = client_without_config.get(
        "/log/growing.log",
        headers={
            "Authorization": jwt_generator.generate({"filename": "growing.log"}),
        },
    )

    mock_lookup_path.assert_called_once()
    assert response.status_code == 200
    assert response.headers["content-length"] == str(len(LOG_DATA))
    assert response.text == LOG_DATA


@pytest.mark.parametrize(
    ("headers", "bodies", "expected_bodies"),
    [
        pytest.param(
            [(b"content-length", b"5")],
            [(b"abcd", True), (b"e, l", True), (b"ater", True), (b"!", False)],
            [(b"abcd", True), (b"e", False)],
            id="grows-by-more-than-a-chunk",
        ),
        pytest.param(
            [(b"content-length", b"4")],
            [(b"abcd", True), (b"", False)],
            [(b"abcd", False)],
            id="ends-on-a-chunk-boundary",
        ),
        pytest.param(
            [],
            [(b"abcd", True), (b"e", False)],
            [(b"abcd", True), (b"e", False)],
            id="no-content-length",
        ),
    ],
)
@pytest.mark.asyncio
async def test_limit_body_to_content_length(headers, bodies, expected_bodies):
    sent = []

    async def send(message):
        sent.append(message)

    send_limited = _limit_body_to_content_length(send)
    start = {"type": "http.response.start", "status": 200, "headers": headers}

    await send_limited(start)
    for body, more_body in bodies:
        await send_limited({"type": "http.response.body", "body": body, "more_body": more_body})

    assert sent == [
        start,
        *(
            {"type": "http.response.body", "body": body, "more_body": more_body}
            for body, more_body in expected_bodies
        ),
    ]
