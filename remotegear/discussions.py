"""Read-only GitHub Discussions activity enumeration via fixed GraphQL queries."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import re
import time
from typing import Any

from remotegear.config import Settings
from remotegear.diagnostics import redact_text
from remotegear.errors import APIError, RemoteGearError, SecurityError, ValidationError
from remotegear.github import GitHubClient, validate_repo

_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_UTC_SUFFIX_PATTERN = re.compile(r"(?:[Zz]|[+-]00:00)$")
_TOKEN_PREFIX = "rgd1"

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 100
MAX_EXCERPT_CHARS = 500
DEFAULT_COMMENTS_FETCH_SIZE = 50
DEFAULT_INITIAL_REPLIES_FETCH_SIZE = 20
DEFAULT_REPLIES_PAGE_FETCH_SIZE = 50
DEFAULT_MAX_REQUESTS_PER_CALL = 12
DEFAULT_CALL_DEADLINE_SECONDS = 25.0
DEFAULT_RESPONSE_BUDGET_BYTES = 262144
_RESPONSE_HEADROOM_BYTES = 4096

COMPLETENESS_NOTE = (
    "Completeness applies only to discussion comments and replies readable by the authenticated "
    "GitHub credential, not to deleted, hidden, or otherwise inaccessible content."
)

_DISCUSSION_COMMENTS_QUERY = """
query RemoteGearDiscussionComments($owner: String!, $repo: String!, $number: Int!, $commentsFirst: Int!, $commentsAfter: String, $repliesFirst: Int!) {
  repository(owner: $owner, name: $repo) {
    discussion(number: $number) {
      id
      number
      title
      url
      createdAt
      updatedAt
      comments(first: $commentsFirst, after: $commentsAfter) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        edges {
          cursor
          node {
            id
            databaseId
            url
            createdAt
            updatedAt
            author {
              login
            }
            replies(first: $repliesFirst) {
              totalCount
              pageInfo {
                hasNextPage
                endCursor
              }
              edges {
                cursor
                node {
                  id
                  databaseId
                  url
                  createdAt
                  updatedAt
                  author {
                    login
                  }
                  replyTo {
                    id
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
""".strip()

_DISCUSSION_COMMENTS_WITH_EXCERPT_QUERY = """
query RemoteGearDiscussionComments($owner: String!, $repo: String!, $number: Int!, $commentsFirst: Int!, $commentsAfter: String, $repliesFirst: Int!) {
  repository(owner: $owner, name: $repo) {
    discussion(number: $number) {
      id
      number
      title
      url
      createdAt
      updatedAt
      comments(first: $commentsFirst, after: $commentsAfter) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        edges {
          cursor
          node {
            id
            databaseId
            url
            createdAt
            updatedAt
            bodyText
            author {
              login
            }
            replies(first: $repliesFirst) {
              totalCount
              pageInfo {
                hasNextPage
                endCursor
              }
              edges {
                cursor
                node {
                  id
                  databaseId
                  url
                  createdAt
                  updatedAt
                  bodyText
                  author {
                    login
                  }
                  replyTo {
                    id
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
""".strip()

_DISCUSSION_REPLIES_QUERY = """
query RemoteGearDiscussionReplies($owner: String!, $repo: String!, $commentId: ID!, $repliesFirst: Int!, $repliesAfter: String) {
  repository(owner: $owner, name: $repo) {
    id
  }
  node(id: $commentId) {
    ... on DiscussionComment {
      id
      url
      discussion {
        number
        repository {
          nameWithOwner
        }
      }
      replies(first: $repliesFirst, after: $repliesAfter) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        edges {
          cursor
          node {
            id
            databaseId
            url
            createdAt
            updatedAt
            author {
              login
            }
            replyTo {
              id
            }
          }
        }
      }
    }
  }
}
""".strip()

_DISCUSSION_REPLIES_WITH_EXCERPT_QUERY = """
query RemoteGearDiscussionReplies($owner: String!, $repo: String!, $commentId: ID!, $repliesFirst: Int!, $repliesAfter: String) {
  repository(owner: $owner, name: $repo) {
    id
  }
  node(id: $commentId) {
    ... on DiscussionComment {
      id
      url
      discussion {
        number
        repository {
          nameWithOwner
        }
      }
      replies(first: $repliesFirst, after: $repliesAfter) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        edges {
          cursor
          node {
            id
            databaseId
            url
            createdAt
            updatedAt
            bodyText
            author {
              login
            }
            replyTo {
              id
            }
          }
        }
      }
    }
  }
}
""".strip()

DISCUSSION_GRAPHQL_QUERIES: frozenset[str] = frozenset({
    _DISCUSSION_COMMENTS_QUERY,
    _DISCUSSION_COMMENTS_WITH_EXCERPT_QUERY,
    _DISCUSSION_REPLIES_QUERY,
    _DISCUSSION_REPLIES_WITH_EXCERPT_QUERY,
})


def validate_owner_repo(owner: str, repo: str) -> tuple[str, str, str]:
    """Validate owner and repository name segments and return (owner, repo, 'owner/repo')."""
    if not isinstance(owner, str) or not isinstance(repo, str):
        raise ValidationError("owner and repo must be non-empty strings.")
    clean_owner = owner.strip()
    clean_repo = repo.strip()
    if not clean_owner or not clean_repo:
        raise ValidationError("owner and repo must be non-empty strings.")
    if clean_owner in {".", ".."} or clean_repo in {".", ".."}:
        raise SecurityError(f"Prohibited repository path '{clean_owner}/{clean_repo}'.")
    if not _SEGMENT_PATTERN.fullmatch(clean_owner) or not _SEGMENT_PATTERN.fullmatch(clean_repo):
        raise ValidationError(
            f"Invalid repository owner/name '{owner}/{repo}'. Expected valid GitHub owner and repository names."
        )
    full_repo = f"{clean_owner}/{clean_repo}"
    o, r = validate_repo(full_repo)
    return o, r, f"{o}/{r}"


def parse_utc_timestamp(value: str, field_name: str) -> tuple[datetime, str]:
    """Parse an explicit UTC ISO-8601 timestamp and return (utc_datetime, canonical_iso_z)."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be an explicit UTC ISO-8601 timestamp.")
    raw = value.strip()
    if not _UTC_SUFFIX_PATTERN.search(raw):
        raise ValidationError(
            f"{field_name} must be an explicit UTC ISO-8601 timestamp ending in 'Z' or '+00:00' (got '{value}')."
        )
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValidationError(f"Invalid {field_name} timestamp '{value}': {exc}") from exc
    if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(None):
        raise ValidationError(f"{field_name} must use UTC timezone ('Z' or '+00:00').")
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc, _format_utc(dt_utc)


def _format_utc(dt: datetime) -> str:
    base = dt.astimezone(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
    if dt.microsecond:
        base = dt.astimezone(timezone.utc).replace(tzinfo=None).isoformat(timespec="microseconds")
    return f"{base}Z"


def _parse_github_timestamp(value: Any) -> tuple[datetime, str] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc, _format_utc(dt_utc)


def derive_continuation_key(settings: Settings, fallback_key: bytes) -> bytes:
    """Derive a dedicated HMAC key for discussion continuation tokens."""
    secret = (settings.oauth_signing_key or settings.auth_token or "").encode("utf-8")
    if not secret:
        secret = fallback_key
    return hmac.new(secret, b"remotegear:discussion_activity:v1", hashlib.sha256).digest()


def compute_auth_context_digest(
    key: bytes,
    *,
    principal: str,
    token: str | None,
    restricted_repo: str | None,
    base_url: str,
) -> str:
    """Bind continuation tokens to the caller identity and GitHub credential context without leaking secrets."""
    token_hash = hashlib.sha256((token or "").encode("utf-8")).hexdigest()
    material = json.dumps(
        [
            principal.strip().casefold(),
            token_hash,
            (restricted_repo or "").strip().casefold(),
            base_url.rstrip("/").casefold(),
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(key, material, hashlib.sha256).hexdigest()


def _binding_digest(
    *,
    owner: str,
    repo: str,
    number: int,
    start_utc: str,
    end_utc: str,
    include_excerpt: bool,
    excerpt_max_chars: int,
) -> str:
    payload = json.dumps(
        [
            owner.casefold(),
            repo.casefold(),
            number,
            start_utc,
            end_utc,
            bool(include_excerpt),
            excerpt_max_chars if include_excerpt else 0,
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _encode_continuation_token(
    key: bytes,
    *,
    bind_digest: str,
    auth_digest: str,
    comments_after: str | None,
    comments_done: bool,
    active_reply: dict[str, Any] | None,
    discussion_meta: dict[str, Any] | None,
) -> str:
    payload = {
        "v": 1,
        "bind": bind_digest,
        "auth": auth_digest,
        "ca": comments_after,
        "cd": bool(comments_done),
        "ar": active_reply,
        "disc": discussion_meta,
    }
    encoded = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64u_encode(hmac.new(key, encoded.encode("ascii"), hashlib.sha256).digest())
    return f"{_TOKEN_PREFIX}.{encoded}.{sig}"


def _decode_continuation_token(
    token: str,
    key: bytes,
    *,
    bind_digest: str,
    auth_digest: str,
) -> dict[str, Any]:
    if not isinstance(token, str) or not token.strip():
        raise ValidationError("continuation_token must be a non-empty string.")
    parts = token.strip().split(".")
    if len(parts) != 3 or parts[0] != _TOKEN_PREFIX or not parts[1] or not parts[2]:
        raise ValidationError("Malformed continuation_token.")
    encoded, sig = parts[1], parts[2]
    expected_sig = _b64u_encode(hmac.new(key, encoded.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected_sig):
        raise SecurityError("Invalid continuation_token signature.")
    try:
        payload = json.loads(_b64u_decode(encoded).decode("utf-8"))
    except Exception as exc:
        raise ValidationError("Malformed continuation_token payload.") from exc
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise ValidationError("Unsupported continuation_token version.")
    token_auth = payload.get("auth")
    if not isinstance(token_auth, str) or not hmac.compare_digest(token_auth, auth_digest):
        raise SecurityError("Continuation token does not match the current authorization context.")
    token_bind = payload.get("bind")
    if not isinstance(token_bind, str) or not hmac.compare_digest(token_bind, bind_digest):
        raise ValidationError(
            "Continuation token does not match the requested repository, discussion, date range, or excerpt options."
        )
    ar = payload.get("ar")
    if ar is not None:
        if not isinstance(ar, dict) or not isinstance(ar.get("cid"), str) or not ar.get("cid"):
            raise ValidationError("Malformed continuation_token reply cursor.")
    return payload


def _build_record(
    node: dict[str, Any],
    *,
    event_type: str,
    created_utc: str,
    updated_utc: str | None,
    parent_comment_id: str | None,
    parent_comment_url: str | None,
    include_excerpt: bool,
    excerpt_max_chars: int,
) -> dict[str, Any]:
    author_obj = node.get("author")
    login = author_obj.get("login") if isinstance(author_obj, dict) else None
    clean_login = login if isinstance(login, str) and login.strip() else None
    reply_to = node.get("replyTo") if isinstance(node.get("replyTo"), dict) else None
    resolved_parent_id = (reply_to.get("id") if reply_to else None) or parent_comment_id

    record: dict[str, Any] = {
        "id": node["id"],
        "database_id": node.get("databaseId") if isinstance(node.get("databaseId"), int) else None,
        "event_type": event_type,
        "author_login": clean_login,
        "author_available": clean_login is not None,
        "created_at": created_utc,
        "updated_at": updated_utc,
        "url": node.get("url") if isinstance(node.get("url"), str) else None,
        "parent_comment_id": resolved_parent_id if event_type == "reply" else None,
        "parent_comment_url": parent_comment_url if event_type == "reply" else None,
    }
    if include_excerpt:
        raw_body = node.get("bodyText") if isinstance(node.get("bodyText"), str) else ""
        sanitized = redact_text(raw_body)
        if len(sanitized) > excerpt_max_chars:
            record["excerpt"] = sanitized[:excerpt_max_chars]
            record["excerpt_truncated"] = True
        else:
            record["excerpt"] = sanitized
            record["excerpt_truncated"] = False
        record["excerpt_untrusted"] = True
    return record


def _estimate_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))


def _classify_api_error(err: APIError) -> tuple[str, bool]:
    diag = err.diagnostic or {}
    classification = str(diag.get("classification") or "")
    if classification == "rate_limit_exceeded" or err.status_code == 429:
        return "rate_limit_exceeded", True
    if classification in {"bad_credentials", "insufficient_permissions", "not_found_or_no_access"}:
        return classification, False
    if err.status_code in {401, 403, 404}:
        return f"http_{err.status_code}", False
    if classification in {"graphql_error", "network_error", "response_too_large"}:
        return classification, classification != "response_too_large"
    if err.status_code in {500, 502, 503, 504}:
        return f"http_{err.status_code}", True
    return "api_error", False


def discussion_error_response(
    err: RemoteGearError,
    *,
    owner: str,
    repo: str,
    number: int,
    start_at: str,
    end_at: str,
) -> dict[str, Any]:
    """Build a structured error response that cannot be mistaken for a complete empty result."""
    out: dict[str, Any] = {
        "repository": f"{owner.strip()}/{repo.strip()}",
        "discussion_number": number,
        "window": {"start_at": start_at, "end_at": end_at, "start_inclusive": True, "end_exclusive": True},
        "status": "error",
        "complete": False,
        "partial_reason": "validation_or_security_error",
        "has_more": False,
        "continuation_token": None,
        "records_returned": 0,
        "records": [],
        "coverage_gaps": [{"kind": err.__class__.__name__, "message": err.message, "resumable": False}],
        "completeness_note": COMPLETENESS_NOTE,
        "error": err.message,
        "error_type": err.__class__.__name__,
    }
    if err.diagnostic:
        out["diagnostic"] = err.diagnostic
    return out


def collect_discussion_activity(
    client: GitHubClient,
    owner: str,
    repo: str,
    number: int,
    *,
    start_at: str,
    end_at: str,
    page_size: int = DEFAULT_PAGE_SIZE,
    continuation_token: str | None = None,
    include_excerpt: bool = False,
    excerpt_max_chars: int = 200,
    signing_key: bytes,
    principal: str = "local",
    comments_fetch_size: int = DEFAULT_COMMENTS_FETCH_SIZE,
    initial_replies_fetch_size: int = DEFAULT_INITIAL_REPLIES_FETCH_SIZE,
    replies_page_fetch_size: int = DEFAULT_REPLIES_PAGE_FETCH_SIZE,
    max_requests_per_call: int = DEFAULT_MAX_REQUESTS_PER_CALL,
    call_deadline_seconds: float = DEFAULT_CALL_DEADLINE_SECONDS,
    max_response_bytes: int = DEFAULT_RESPONSE_BUDGET_BYTES,
) -> dict[str, Any]:
    """Enumerate qualifying discussion comments and nested replies in [start_at, end_at) UTC."""
    clean_owner, clean_repo, full_repo = validate_owner_repo(owner, repo)
    if type(number) is not int or number < 1:
        raise ValidationError("number must be a positive integer.")
    start_dt, start_utc = parse_utc_timestamp(start_at, "start_at")
    end_dt, end_utc = parse_utc_timestamp(end_at, "end_at")
    if start_dt >= end_dt:
        raise ValidationError("start_at must be strictly earlier than end_at.")
    if type(page_size) is not int or not 1 <= page_size <= MAX_PAGE_SIZE:
        raise ValidationError(f"page_size must be an integer between 1 and {MAX_PAGE_SIZE}.")
    if type(excerpt_max_chars) is not int or not 1 <= excerpt_max_chars <= MAX_EXCERPT_CHARS:
        raise ValidationError(f"excerpt_max_chars must be an integer between 1 and {MAX_EXCERPT_CHARS}.")

    bind_digest = _binding_digest(
        owner=clean_owner,
        repo=clean_repo,
        number=number,
        start_utc=start_utc,
        end_utc=end_utc,
        include_excerpt=include_excerpt,
        excerpt_max_chars=excerpt_max_chars,
    )
    auth_digest = compute_auth_context_digest(
        signing_key,
        principal=principal,
        token=getattr(client, "token", None),
        restricted_repo=getattr(client, "restricted_repo", None),
        base_url=getattr(client, "base_url", "https://api.github.com"),
    )

    comments_after: str | None = None
    comments_done = False
    active_reply: dict[str, Any] | None = None
    discussion_meta: dict[str, Any] | None = None

    if continuation_token is not None:
        state = _decode_continuation_token(
            continuation_token,
            signing_key,
            bind_digest=bind_digest,
            auth_digest=auth_digest,
        )
        comments_after = state.get("ca")
        comments_done = bool(state.get("cd"))
        active_reply = state.get("ar")
        if isinstance(state.get("disc"), dict):
            discussion_meta = state["disc"]

    comments_query = _DISCUSSION_COMMENTS_WITH_EXCERPT_QUERY if include_excerpt else _DISCUSSION_COMMENTS_QUERY
    replies_query = _DISCUSSION_REPLIES_WITH_EXCERPT_QUERY if include_excerpt else _DISCUSSION_REPLIES_QUERY

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    coverage_gaps: list[dict[str, Any]] = []
    graphql_requests = 0
    comments_scanned = 0
    replies_scanned = 0
    duplicate_ids_skipped = 0
    unavailable_author_records = 0
    truncated = False
    partial_reason: str | None = None
    upstream_error: APIError | None = None
    upstream_resumable = False

    started_monotonic = time.monotonic()
    deadline = started_monotonic + max(0.05, float(call_deadline_seconds))
    effective_budget = max(4096, int(max_response_bytes) - _RESPONSE_HEADROOM_BYTES)

    def _base_response(*, status: str, has_more: bool, next_token: str | None) -> dict[str, Any]:
        resp: dict[str, Any] = {
            "repository": full_repo,
            "discussion_number": number,
            "discussion": discussion_meta,
            "window": {
                "start_at": start_utc,
                "end_at": end_utc,
                "start_inclusive": True,
                "end_exclusive": True,
                "filtered_by": "createdAt",
            },
            "metadata_only": not include_excerpt,
            "status": status,
            "complete": status == "complete",
            "has_more": has_more,
            "continuation_token": next_token,
            "records_returned": len(records),
            "records": records,
            "coverage_gaps": coverage_gaps,
            "stats": {
                "graphql_requests": graphql_requests,
                "top_level_comments_scanned": comments_scanned,
                "replies_scanned": replies_scanned,
                "duplicate_ids_skipped_in_page": duplicate_ids_skipped,
                "unavailable_author_records_in_page": unavailable_author_records,
            },
            "completeness_note": COMPLETENESS_NOTE,
        }
        if partial_reason is not None:
            resp["partial_reason"] = partial_reason
        if truncated:
            resp["truncated"] = True
        return resp

    def _can_emit_record(candidate: dict[str, Any]) -> bool:
        nonlocal partial_reason, truncated
        if len(records) >= page_size:
            partial_reason = "page_size_reached"
            return False
        probe_payload = _base_response(status="partial", has_more=True, next_token="x" * 200)
        probe_payload["records"] = [*records, candidate]
        if _estimate_bytes(probe_payload) > effective_budget:
            partial_reason = "response_budget_reached" if records else "response_budget_truncated"
            truncated = True
            return False
        return True

    def _budget_or_deadline_exhausted() -> str | None:
        if graphql_requests >= max_requests_per_call:
            return "request_budget_reached"
        if time.monotonic() >= deadline:
            return "deadline_reached"
        return None

    def _process_node(
        node: Any,
        *,
        event_type: str,
        parent_id: str | None,
        parent_url: str | None,
    ) -> str:
        """Validate, filter, deduplicate, and append one comment or reply. Returns 'ok', 'stop', or 'gap'."""
        nonlocal duplicate_ids_skipped, unavailable_author_records
        if not isinstance(node, dict) or not isinstance(node.get("id"), str) or not node["id"]:
            coverage_gaps.append({
                "kind": "unreadable_node",
                "message": f"Skipped an unreadable {event_type} node without a valid id.",
                "resumable": False,
            })
            return "gap"
        parsed_created = _parse_github_timestamp(node.get("createdAt"))
        if parsed_created is None:
            coverage_gaps.append({
                "kind": "invalid_timestamp",
                "node_id": node["id"],
                "message": f"Node {node['id']} has a missing or invalid createdAt timestamp.",
                "resumable": False,
            })
            return "gap"
        created_dt, created_utc = parsed_created
        if not (start_dt <= created_dt < end_dt):
            return "ok"
        if node["id"] in seen_ids:
            duplicate_ids_skipped += 1
            return "ok"
        parsed_updated = _parse_github_timestamp(node.get("updatedAt"))
        updated_utc = parsed_updated[1] if parsed_updated is not None else None
        record = _build_record(
            node,
            event_type=event_type,
            created_utc=created_utc,
            updated_utc=updated_utc,
            parent_comment_id=parent_id,
            parent_comment_url=parent_url,
            include_excerpt=include_excerpt,
            excerpt_max_chars=excerpt_max_chars,
        )
        if not _can_emit_record(record):
            return "stop"
        seen_ids.add(node["id"])
        if not record["author_available"]:
            unavailable_author_records += 1
        records.append(record)
        return "ok"

    def _drain_reply_pages(
        comment_id: str,
        parent_url: str | None,
        initial_after: str | None,
    ) -> tuple[bool, str | None]:
        """Paginate remaining replies for one top-level comment. Returns (finished, resume_cursor)."""
        nonlocal graphql_requests, replies_scanned, partial_reason, upstream_error, upstream_resumable
        reply_after = initial_after
        while True:
            reason = _budget_or_deadline_exhausted()
            if reason is not None:
                partial_reason = reason
                return False, reply_after
            try:
                graphql_requests += 1
                data = client.graphql(
                    replies_query,
                    {
                        "owner": clean_owner,
                        "repo": clean_repo,
                        "commentId": comment_id,
                        "repliesFirst": replies_page_fetch_size,
                        "repliesAfter": reply_after,
                    },
                )
            except APIError as err:
                _, upstream_resumable = _classify_api_error(err)
                upstream_error = err
                return False, reply_after

            if not isinstance(data, dict) or not isinstance(data.get("repository"), dict):
                coverage_gaps.append({
                    "kind": "repository_inaccessible",
                    "message": f"Repository '{full_repo}' is inaccessible while paginating replies.",
                    "resumable": False,
                })
                return False, None

            node = data.get("node")
            if not isinstance(node, dict) or not isinstance(node.get("replies"), dict):
                coverage_gaps.append({
                    "kind": "comment_inaccessible",
                    "comment_id": comment_id,
                    "message": f"Parent comment '{comment_id}' is inaccessible while paginating replies.",
                    "resumable": False,
                })
                return False, None

            disc_info = node.get("discussion") or {}
            disc_repo = ((disc_info.get("repository") or {}).get("nameWithOwner") or "").casefold()
            if disc_repo != full_repo.casefold() or disc_info.get("number") != number:
                coverage_gaps.append({
                    "kind": "comment_scope_mismatch",
                    "comment_id": comment_id,
                    "message": "Reply node does not belong to the requested repository and discussion.",
                    "resumable": False,
                })
                return False, None

            resolved_parent_url = node.get("url") if isinstance(node.get("url"), str) else parent_url
            replies_conn = node["replies"]
            edges = replies_conn.get("edges")
            page_info = replies_conn.get("pageInfo") or {}
            if not isinstance(edges, list):
                coverage_gaps.append({
                    "kind": "malformed_replies_connection",
                    "comment_id": comment_id,
                    "message": "GraphQL replies.edges was not a list.",
                    "resumable": False,
                })
                return False, None

            last_cursor = reply_after
            for edge in edges:
                if not isinstance(edge, dict) or not isinstance(edge.get("cursor"), str) or not edge["cursor"]:
                    coverage_gaps.append({
                        "kind": "unreadable_reply_edge",
                        "comment_id": comment_id,
                        "message": "Skipped a reply edge without a valid cursor.",
                        "resumable": False,
                    })
                    continue
                replies_scanned += 1
                outcome = _process_node(
                    edge.get("node"),
                    event_type="reply",
                    parent_id=comment_id,
                    parent_url=resolved_parent_url,
                )
                if outcome == "stop":
                    return False, last_cursor
                last_cursor = edge["cursor"]

            has_next = bool(page_info.get("hasNextPage"))
            if not has_next:
                return True, None
            end_cursor = page_info.get("endCursor")
            if not isinstance(end_cursor, str) or not end_cursor:
                coverage_gaps.append({
                    "kind": "missing_cursor",
                    "comment_id": comment_id,
                    "message": "GitHub reported hasNextPage=true for replies without an endCursor.",
                    "resumable": False,
                })
                return False, None
            reply_after = end_cursor

    stopped = False

    if active_reply is not None:
        finished, resume_reply_cursor = _drain_reply_pages(
            active_reply["cid"],
            active_reply.get("curl"),
            active_reply.get("ra"),
        )
        if not finished:
            active_reply = (
                {"cid": active_reply["cid"], "ra": resume_reply_cursor, "curl": active_reply.get("curl")}
                if resume_reply_cursor is not None or upstream_resumable or partial_reason is not None
                else None
            )
            stopped = True
        else:
            active_reply = None

    while not stopped and not comments_done:
        reason = _budget_or_deadline_exhausted()
        if reason is not None:
            partial_reason = reason
            stopped = True
            break

        try:
            graphql_requests += 1
            data = client.graphql(
                comments_query,
                {
                    "owner": clean_owner,
                    "repo": clean_repo,
                    "number": number,
                    "commentsFirst": comments_fetch_size,
                    "commentsAfter": comments_after,
                    "repliesFirst": initial_replies_fetch_size,
                },
            )
        except APIError as err:
            _, upstream_resumable = _classify_api_error(err)
            upstream_error = err
            stopped = True
            break

        repo_node = data.get("repository") if isinstance(data, dict) else None
        disc_node = repo_node.get("discussion") if isinstance(repo_node, dict) else None
        if not isinstance(repo_node, dict) or not isinstance(disc_node, dict):
            coverage_gaps.append({
                "kind": "discussion_inaccessible",
                "message": f"Discussion #{number} in '{full_repo}' was not found or is inaccessible.",
                "resumable": False,
            })
            return {
                **_base_response(status="error", has_more=False, next_token=None),
                "partial_reason": "discussion_inaccessible",
                "error": f"Discussion #{number} in '{full_repo}' was not found or is inaccessible.",
                "error_type": "APIError",
            }

        if discussion_meta is None:
            comments_conn_meta = disc_node.get("comments") if isinstance(disc_node.get("comments"), dict) else {}
            discussion_meta = {
                "id": disc_node.get("id"),
                "number": disc_node.get("number", number),
                "title": disc_node.get("title"),
                "url": disc_node.get("url"),
                "created_at": (_parse_github_timestamp(disc_node.get("createdAt")) or (None, None))[1],
                "updated_at": (_parse_github_timestamp(disc_node.get("updatedAt")) or (None, None))[1],
                "top_level_comments_total": (
                    comments_conn_meta.get("totalCount")
                    if isinstance(comments_conn_meta.get("totalCount"), int)
                    else None
                ),
            }

        comments_conn = disc_node.get("comments")
        if not isinstance(comments_conn, dict) or not isinstance(comments_conn.get("edges"), list):
            coverage_gaps.append({
                "kind": "malformed_comments_connection",
                "message": "GraphQL discussion.comments connection was malformed.",
                "resumable": False,
            })
            stopped = True
            break

        edges = comments_conn["edges"]
        page_info = comments_conn.get("pageInfo") or {}
        comments_has_next = bool(page_info.get("hasNextPage"))
        last_completed_comment_cursor = comments_after

        for idx, edge in enumerate(edges):
            if not isinstance(edge, dict) or not isinstance(edge.get("cursor"), str) or not edge["cursor"]:
                coverage_gaps.append({
                    "kind": "unreadable_comment_edge",
                    "message": "Skipped a top-level comment edge without a valid cursor.",
                    "resumable": False,
                })
                continue

            comment_cursor = edge["cursor"]
            comment_node = edge.get("node")
            comments_scanned += 1
            comment_outcome = _process_node(
                comment_node,
                event_type="comment",
                parent_id=None,
                parent_url=None,
            )
            if comment_outcome == "stop":
                comments_after = last_completed_comment_cursor
                stopped = True
                break

            if isinstance(comment_node, dict) and isinstance(comment_node.get("id"), str) and comment_node["id"]:
                comment_id = comment_node["id"]
                comment_url = comment_node.get("url") if isinstance(comment_node.get("url"), str) else None
                replies_conn = comment_node.get("replies")
                if not isinstance(replies_conn, dict) or not isinstance(replies_conn.get("edges"), list):
                    coverage_gaps.append({
                        "kind": "malformed_replies_connection",
                        "comment_id": comment_id,
                        "message": f"Replies connection for comment '{comment_id}' was malformed.",
                        "resumable": False,
                    })
                else:
                    reply_edges = replies_conn["edges"]
                    reply_page_info = replies_conn.get("pageInfo") or {}
                    last_reply_cursor: str | None = None
                    reply_stopped = False
                    for r_edge in reply_edges:
                        if not isinstance(r_edge, dict) or not isinstance(r_edge.get("cursor"), str) or not r_edge["cursor"]:
                            coverage_gaps.append({
                                "kind": "unreadable_reply_edge",
                                "comment_id": comment_id,
                                "message": "Skipped a reply edge without a valid cursor.",
                                "resumable": False,
                            })
                            continue
                        replies_scanned += 1
                        r_outcome = _process_node(
                            r_edge.get("node"),
                            event_type="reply",
                            parent_id=comment_id,
                            parent_url=comment_url,
                        )
                        if r_outcome == "stop":
                            comments_after = comment_cursor
                            comments_done = (not comments_has_next) and (idx == len(edges) - 1)
                            active_reply = {"cid": comment_id, "ra": last_reply_cursor, "curl": comment_url}
                            reply_stopped = True
                            stopped = True
                            break
                        last_reply_cursor = r_edge["cursor"]

                    if reply_stopped:
                        break

                    if bool(reply_page_info.get("hasNextPage")):
                        reply_end = reply_page_info.get("endCursor")
                        if not isinstance(reply_end, str) or not reply_end:
                            coverage_gaps.append({
                                "kind": "missing_cursor",
                                "comment_id": comment_id,
                                "message": "GitHub reported hasNextPage=true for inline replies without an endCursor.",
                                "resumable": False,
                            })
                        else:
                            finished, resume_reply_cursor = _drain_reply_pages(comment_id, comment_url, reply_end)
                            if not finished:
                                comments_after = comment_cursor
                                comments_done = (not comments_has_next) and (idx == len(edges) - 1)
                                active_reply = (
                                    {"cid": comment_id, "ra": resume_reply_cursor, "curl": comment_url}
                                    if resume_reply_cursor is not None or upstream_resumable or partial_reason is not None
                                    else None
                                )
                                stopped = True
                                break

            last_completed_comment_cursor = comment_cursor
            if len(records) >= page_size:
                if (not comments_has_next) and (idx == len(edges) - 1) and not coverage_gaps:
                    comments_done = True
                else:
                    partial_reason = "page_size_reached"
                    comments_after = comment_cursor
                    stopped = True
                break

        if stopped or comments_done:
            break

        if not comments_has_next:
            comments_done = True
            break

        end_cursor = page_info.get("endCursor")
        if not isinstance(end_cursor, str) or not end_cursor:
            coverage_gaps.append({
                "kind": "missing_cursor",
                "message": "GitHub reported hasNextPage=true for comments without an endCursor.",
                "resumable": False,
            })
            stopped = True
            break
        comments_after = end_cursor

    if upstream_error is not None:
        classification, resumable = _classify_api_error(upstream_error)
        can_resume = resumable and (active_reply is not None or not comments_done)
        next_tok = (
            _encode_continuation_token(
                signing_key,
                bind_digest=bind_digest,
                auth_digest=auth_digest,
                comments_after=comments_after,
                comments_done=comments_done,
                active_reply=active_reply,
                discussion_meta=discussion_meta,
            )
            if can_resume
            else None
        )
        coverage_gaps.append({
            "kind": classification,
            "message": upstream_error.message,
            "resumable": can_resume,
        })
        partial_reason = "upstream_error"
        had_progress = len(records) > 0 or graphql_requests > 1
        status = "partial" if had_progress else "error"
        resp = _base_response(status=status, has_more=can_resume and next_tok is not None, next_token=next_tok)
        resp["error"] = upstream_error.message
        resp["error_type"] = "APIError"
        if upstream_error.diagnostic:
            resp["diagnostic"] = upstream_error.diagnostic
        return resp

    if not records and partial_reason == "response_budget_truncated":
        coverage_gaps.append({
            "kind": "response_budget_truncated",
            "message": "Even a single record exceeded the configured response byte budget.",
            "resumable": False,
        })
        return {
            **_base_response(status="error", has_more=False, next_token=None),
            "error": "Even a single record exceeded the configured response byte budget.",
            "error_type": "ValidationError",
        }

    has_non_resumable_gap = any(not g.get("resumable") for g in coverage_gaps)
    if comments_done and active_reply is None and not stopped and not has_non_resumable_gap:
        return _base_response(status="complete", has_more=False, next_token=None)

    can_resume = not has_non_resumable_gap and (active_reply is not None or not comments_done)
    next_tok = (
        _encode_continuation_token(
            signing_key,
            bind_digest=bind_digest,
            auth_digest=auth_digest,
            comments_after=comments_after,
            comments_done=comments_done,
            active_reply=active_reply,
            discussion_meta=discussion_meta,
        )
        if can_resume
        else None
    )
    if partial_reason is None and has_non_resumable_gap:
        partial_reason = str(coverage_gaps[0].get("kind") or "coverage_gap")
    return _base_response(status="partial", has_more=can_resume and next_tok is not None, next_token=next_tok)
