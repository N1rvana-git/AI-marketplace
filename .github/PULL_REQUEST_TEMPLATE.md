# Pull Request

> Fill this template in **before** requesting review. The tier you choose decides
> which checks are mandatory; mis-classifying a high-risk change as Tier 1 is a
> review blocker. When in doubt, classify **up**.

## 1. Summary

- **What changed:**
- **Why (incident / user story / tech debt):**
- **Related issue / doc:**
- **Screenshots / terminal output (UI or API contract changes):**

## 2. Risk tier (pick exactly one)

| Tier | Scope | Examples |
| --- | --- | --- |
| **Tier 1 - Low risk** | Docs, comments, pure refactors with unchanged behaviour, new tests for existing behaviour, dev tooling | README, typo fixes, lint-only changes, coverage additions |
| **Tier 2 - Standard business** | Feature/bugfix work inside one module, additive schema changes, new read endpoints, performance work | item search tuning, dashboard aggregates, notification tasks |
| **Tier 3 - High risk** | `src/app/modules/auth/**`, `src/app/modules/orders/**`, `src/app/modules/chat/approvals.py`, `src/app/core/middleware.py`, `src/app/core/config.py`, `src/app/core/security.py`, `alembic/versions/**`, `alembic/env.py`, `src/app/modules/chat/tools.py`, anything touching money, stock, tokens, PII, rate limits or request-body handling | token revocation, approval fencing, body-size limits, migrations, agent tools |

- [ ] **Tier 1 - Low risk**
- [ ] **Tier 2 - Standard business**
- [ ] **Tier 3 - High risk** (requires two reviewers, one being a code owner of the touched Tier 3 path)

**Touched Tier 3 paths (list them):**

```
<path:line - one per line, or "none">
```

## 3. Mandatory checks

### 3.1 All tiers

- [ ] `pytest` is green locally; I did not delete, weaken or skip an existing assertion.
- [ ] `ruff check src/app tests` and `ruff format --check src/app tests` pass.
- [ ] `mypy` passes.
- [ ] No secret, token, password, private key or real user data is added to the diff, tests, fixtures or logs.
- [ ] Public API changes are reflected in `docs/` and, if they affect the Vue frontend, in `docs/FRONTEND-INTEGRATION.md`.

### 3.2 Tier 2 and Tier 3

- [ ] **Tests are honest (anti-cheat review).** I reviewed `git diff -- tests/` line by line:
  - [ ] no assertion was removed, loosened (e.g. `== 200` -> `in (200, 500)`) or `xfail`/`skip`-ed;
  - [ ] no new test mocks the security/authorisation/transaction logic it claims to cover;
  - [ ] new negative tests fail on the old code (I verified by reverting the fix locally or reasoning from the diff).
- [ ] **Concurrency & idempotency:** the change is safe when two requests / two replicas execute it at the same time. Compare-and-set / unique constraints / idempotency keys were considered, not just "SELECT then UPDATE".
- [ ] **Error contract:** new failures raise a domain error with a stable `error.code` and a `trace_id`; no internal exception text leaks to clients.
- [ ] **Observability:** new failure modes are logged with enough context (no PII) to debug from a trace id alone.

### 3.3 Tier 3 only

- [ ] **IDOR / PII:** every new or changed endpoint that takes an id verifies ownership or admin role; public responses are projected through a schema that omits `email`, `phone`, `role` and `feishu_open_id` (see `UserPublicProfile`).
- [ ] **Authentication:** token claims (`sub`, `exp`, `tv`, `orig_iat`) were reviewed; revocation, absolute session lifetime and legacy-token fallback still behave as documented.
- [ ] **Money / stock / approvals:** the side effect and the state transition are in the **same transaction** or protected by a fencing compare-and-set; a lost race rolls back instead of double-spending. Link the test that proves it.
- [ ] **Migration safety:** `upgrade` **and** `downgrade` were executed locally (SQLite *and* PostgreSQL where the row count matters); the migration is additive or has a documented backfill; it is safe on a non-empty table. CI job `Migrations apply cleanly` and the `test_migrations.py` coverage were extended.
- [ ] **Resource limits:** any new list/query has an explicit upper bound, and any new upload path stays inside `MAX_UPLOAD_BYTES` / `MAX_REQUEST_BYTES`.
- [ ] **Security scan:** I ran `bandit -r src/app -ll` (and `pip-audit` when dependencies changed) locally, or the CI `Security scan` job is green on this branch. New findings are fixed, not ignored.
- [ ] **Rollback plan (required):**
  - How to revert: `<revert commit / disable flag / alembic downgrade <rev>>`
  - Data written by the new code that the old code cannot read:
  - Time-to-rollback estimate:
- [ ] **Load / concurrency evidence (required for hot paths):** attach the command and the numbers (p95 latency, error rate, pool saturation) from `scripts/perf/` or an equivalent probe, before vs after.
- [ ] **Two reviewers approved**, one from the code owners of each Tier 3 path.

## 4. Verification log

Paste the real, unedited output of the commands you ran:

```text
$ pytest tests/security/ tests/chaos/ -v
<output>

$ pytest
<output>

$ ruff check src/app tests
<output>

$ ruff format --check src/app tests
<output>

$ mypy
<output>

$ bandit -r src/app -ll
<output, if available>
```

## 5. Reviewer checklist (reviewer fills in)

- [ ] I read the production code first and the tests second.
- [ ] I checked `git diff -- tests/` and confirmed no assertion was weakened.
- [ ] I checked the Tier classification matches the touched paths.
- [ ] I checked the rollback plan is executable and the migration downgrade works.
- [ ] For Tier 3: I checked the transaction boundaries / CAS conditions myself.
