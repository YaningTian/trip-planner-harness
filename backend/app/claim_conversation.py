"""Explicitly assign one legacy anonymous conversation to a browser device."""

from __future__ import annotations

import argparse

from .services.conversation_service import ConversationService


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Claim one pre-device-binding conversation. Run locally only."
    )
    parser.add_argument("conversation_id")
    parser.add_argument("device_id")
    parser.add_argument("--database")
    args = parser.parse_args()
    if not 8 <= len(args.device_id) <= 128:
        parser.error("device_id must contain 8-128 characters")
    claimed = ConversationService(args.database).claim_legacy(
        args.conversation_id, args.device_id
    )
    if not claimed:
        raise SystemExit("Conversation is missing or already owned; no changes made.")
    print("Conversation ownership assigned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
