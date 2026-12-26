"""Run fixed route-conformance fixtures through an opted-in loopback agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from urllib.parse import quote, urlsplit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Isolated loopback origin with explicit port")
    parser.add_argument("--agent", required=True, help="Routed agent name on the isolated host")
    parser.add_argument("--expected-agent-did", required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-setting", required=True)
    parser.add_argument("--max-requests", required=True, type=int)
    parser.add_argument("--max-output-tokens", required=True, type=int)
    args = vars(parser.parse_args(argv))
    if os.environ.get("KESTREL_LIVE_TESTS") != "1":
        parser.error("set KESTREL_LIVE_TESTS=1 to permit live conformance")
    key = os.environ.get("KESTREL_ROUTE_CONFORMANCE_API_KEY")
    if not key:
        parser.error("set KESTREL_ROUTE_CONFORMANCE_API_KEY to the isolated host's API key")
    try:
        target = urlsplit(args.pop("base_url"))
        valid = (
            target.scheme == "http" and target.hostname in {"127.0.0.1", "::1"}
            and target.port and not (target.username or target.password or target.query or target.fragment)
            and target.path in ("", "/")
        )
    except ValueError:
        valid = False
    if not valid:
        parser.error("use an HTTP loopback IP with an explicit port and no credentials or path")
    agent = args.pop("agent")

    import httpx
    from pydantic import ValidationError

    from kestrel_sovereign.llm.route_conformance import (
        SUITE_REVISION,
        ConformanceRequest,
    )

    try:
        probe = ConformanceRequest(suite_revision=SUITE_REVISION, **args)
    except ValidationError:
        parser.error("provide a valid exact route, model, DID, reasoning setting and positive budget")
    url = f"http://{target.netloc}/api/agents/{quote(agent, safe='')}/api/agent/invoke"
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=300) as client:
        response = client.post(
            url, json={"route_conformance": probe.model_dump()}, headers={"X-API-Key": key},
        )
        if response.status_code == 409 and response.headers.get("content-type") == "application/json":
            error = response.json().get("error", {})
            if error.get("code") == "route_conformance_unavailable":
                print(error["message"], file=sys.stderr)
                return 1
        response.raise_for_status()
    result = response.json()
    if "route_conformance" not in result:
        print(result.get("response") or "The invoke request returned no conformance record.", file=sys.stderr)
        return 1
    record = result["route_conformance"]
    print(json.dumps(record, indent=2))
    return 1 if record["serving_model"] is None or any(
        check["status"] == "failed" for check in record["checks"].values()
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())
