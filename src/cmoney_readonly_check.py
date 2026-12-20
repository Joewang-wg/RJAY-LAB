"""Read-only connectivity check for CMoney virtual stock account.

This module intentionally has NO order-submission or cancellation functions.
It logs only success/count metadata; account balances, holdings, order details,
credentials, cookies, and account IDs are never printed or uploaded.
"""
from __future__ import annotations

import json
import os
import re
import sys
from html.parser import HTMLParser
from typing import Dict, List

import requests


BASE = "https://www.cmoney.tw"
LOGIN_URL = f"{BASE}/member/login/"
MAIN_URL = f"{BASE}/vt/main-page.aspx"
ACCOUNT_URL = f"{BASE}/vt/ashx/accountdata.ashx"


class HiddenInputParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hidden: Dict[str, str] = {}

    def handle_starttag(self, tag, attrs) -> None:
        if tag.lower() != "input":
            return
        item = dict(attrs)
        if item.get("type", "").lower() == "hidden" and item.get("name"):
            self.hidden[item["name"]] = item.get("value", "")


def get_json(session: requests.Session, params: dict) -> object:
    response = session.get(
        ACCOUNT_URL, params=params, timeout=(10, 25),
        headers={"Referer": MAIN_URL},
    )
    response.raise_for_status()
    try:
        return response.json()
    except json.JSONDecodeError as exc:
        raise RuntimeError("CMoney returned a non-JSON account response") from exc


def main() -> int:
    account = os.environ.get("CMONEY_ACCOUNT", "").strip()
    password = os.environ.get("CMONEY_PASSWORD", "")
    requested_aid = os.environ.get("CMONEY_AID", "").strip()

    if not account or not password:
        raise RuntimeError("Missing required GitHub Actions secrets")

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; RJAY-LAB-readonly-check/1.0)",
    })

    page = session.get(LOGIN_URL, timeout=(10, 25))
    page.raise_for_status()
    parser = HiddenInputParser()
    parser.feed(page.text)

    if not parser.hidden:
        raise RuntimeError("Could not read CMoney login form; page may have changed")

    payload = dict(parser.hidden)
    payload.update({
        "ctl00$ContentPlaceHolder1$account": account,
        "ctl00$ContentPlaceHolder1$pw": password,
        "ctl00$ContentPlaceHolder1$loginBtn": "登入",
        "ctl00$ContentPlaceHolder1$check": "on",
    })

    login = session.post(LOGIN_URL, data=payload, timeout=(10, 25))
    login.raise_for_status()

    main_page = session.get(MAIN_URL, timeout=(10, 25))
    main_page.raise_for_status()
    aids: List[str] = re.findall(r"aid=(\d+)", main_page.text)
    aids = list(dict.fromkeys(aids))
    if not aids:
        raise RuntimeError("Login was not confirmed; no virtual account ID was found")

    aid = requested_aid or aids[0]
    if aid not in aids:
        raise RuntimeError("Configured CMoney account ID is not available to this login")

    # Read-only endpoints copied from the public CMoneyVirtualAccount wrapper.
    account_info = get_json(session, {
        "act": "AccountInfo", "aid": aid,
    })
    positions = get_json(session, {
        "act": "InventoryDetail", "aid": aid,
    })
    open_orders = get_json(session, {
        "act": "EntrustQuery", "aid": aid,
    })

    if not isinstance(account_info, dict):
        raise RuntimeError("Unexpected account-info response shape")
    if not isinstance(positions, list) or not isinstance(open_orders, list):
        raise RuntimeError("Unexpected positions/orders response shape")

    # Do not print balances, holdings, order details, account IDs, or credentials.
    print("CMONEY_READONLY_CHECK=OK")
    print(f"VIRTUAL_ACCOUNTS_FOUND={len(aids)}")
    print(f"POSITIONS_ROWS={len(positions)}")
    print(f"OPEN_ORDER_ROWS={len(open_orders)}")
    print("ACCOUNT_INFO_READ=OK")
    print("NO_ORDERS_SUBMITTED=YES")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Error messages are deliberately generic to avoid leaking server data.
        print(f"CMONEY_READONLY_CHECK=FAILED ({type(exc).__name__})", file=sys.stderr)
        raise SystemExit(1)
